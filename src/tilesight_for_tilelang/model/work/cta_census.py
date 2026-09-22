"""Count source Work without synchronization events, DAGs, or cost binding.

The only dynamic interpreter is the existing scalar quantity resolver. The
small structural walk selects branches/loop iterations; it never interprets
matrix contents or barrier generations. Spatial multiplicity stays in Work.
"""
from collections import Counter, defaultdict
from itertools import product
from math import prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.cta_work import CTAWorkCount, SourceCTAWorkCensus
from tilesight_for_tilelang.contracts.work import AccessProjectionSet, LogicalWorkSpec
from tilesight_for_tilelang.model.graph.contextual_cta import _WorkConditions
from tilesight_for_tilelang.model.graph.partition import (
    infer_warp_specialized_partitions, partition_thread_coordinates,
)
from tilesight_for_tilelang.model.values.finite_state import FiniteScalarState
from tilesight_for_tilelang.model.values.iteration import ContextualLoopBounds
from tilesight_for_tilelang.model.graph.actor_execution import actor_execution_steps, generic_prelude_regions


class _ExitLoop(Exception):
    def __init__(self, region_id):
        self.region_id = region_id


class _Census:
    def __init__(self, source, work, resolver, iteration_budget):
        self.source, self.work = source, work
        self.conditions = _WorkConditions(source, resolver)
        if self.conditions.errors:
            raise ValueError(";".join(sorted(self.conditions.errors)))
        self.index = self.conditions.index
        self.semantic = self.conditions.semantic
        self.query = self.conditions.query
        self.bounds = ContextualLoopBounds(source)
        self.time_axes = self.conditions.time_axes
        if not set(self.time_axes) <= set(work.domain_ownership.lifted_axis_ids):
            raise ValueError("cta_census_time_axes_not_external")
        self.partitions = infer_warp_specialized_partitions(self.semantic)
        self.operations = {o.id: o for o in self.semantic.operations}
        self.phase_actors = {p.id: p.actor_id for p in source.graph.phases}
        self.phase_operations, self.operation_phase, self.amounts = {}, {}, {}
        self.dynamic = {}
        for phase in work.phases:
            ids = tuple(item.operation_id for item in phase.operations)
            if ids != phase.operation_ids:
                raise ValueError("cta_census_work_operation_identity_mismatch")
            if not ids:
                continue
            self.phase_operations[phase.phase_id] = ids
            self.dynamic[phase.phase_id] = tuple(c for c in self.conditions.conditions[phase.phase_id] if c[-1])
            for item in phase.operations:
                if item.operation_id in self.operation_phase:
                    raise ValueError("cta_census_duplicate_work_owner")
                compute, access = item.compute.value, item.access.value
                if (item.compute.status != "complete" or not isinstance(compute, LogicalWorkSpec)
                        or item.access.status != "complete" or not isinstance(access, AccessProjectionSet)
                        or access.read_bytes is None or access.write_bytes is None):
                    raise ValueError("cta_census_work_quantity_incomplete:" + item.operation_id)
                self.operation_phase[item.operation_id] = phase.phase_id
                self.amounts[item.operation_id] = (compute.flops, access.read_bytes, access.write_bytes)
        entry_regions = {r for phase in source.graph.phases if phase.actor_id == "actor:generic"
                         for r in phase.semantic_region_ids}
        self.prelude_roots = generic_prelude_regions(self.semantic, source.graph,
            tuple(p.region_id for p in self.partitions), index=self.index)
        covered = {op.id for op in self.semantic.operations if any(
            root == op.region_id or root in self.index.ancestor_ids[op.region_id]
            for root in self.prelude_roots)}
        self.entries = tuple(sorted((op for op in self.semantic.operations
                                     if op.region_id in entry_regions and op.id not in covered),
                                    key=lambda op: self.query.preorder[op.region_id]))
        self.budget = iteration_budget
        self.statistics = Counter()

    def exact(self, expression, region, coordinates):
        query = self.bound.at_axis_values(coordinates).with_finite_state(self.state.view())
        result = query.evaluate(expression, region).exact
        if type(result) not in {int, bool, str}:
            raise ValueError("cta_census_value_unresolved:" + expression)
        return result

    def count_operation(self, operation, coordinates, participants, *, entry=False):
        phase = self.operation_phase.get(operation.id)
        if phase is None:
            return
        if not entry and participants != self.members:
            raise ValueError("cta_census_partial_actor_work:" + phase)
        roots = self.dynamic[phase]
        if entry and roots:
            raise ValueError("cta_census_entry_work_requires_context:" + phase)
        for label, root, expected, region, _ in roots:
            value = self.exact(root, region, coordinates)
            if expected is None or value != expected:
                raise ValueError("cta_census_work_differs_from_static:" + label)
        self.counts[operation.id] += 1

    def walk(self, region_id, coordinates, participants):
        if not participants:
            return
        self.statistics['region_visits'] += 1
        region = self.index.regions[region_id]
        control = self.index.controls.get(region.control_id)
        if control and control.kind == "persistent_break":
            if (control.control_identity not in {"tl.break_loop", "tl.loop_break", "tl.tileop.break_loop"}
                    or control.loop_region_id not in self.loop_stack or participants != self.members):
                raise ValueError("cta_census_loop_exit_unsupported:" + control.id)
            raise _ExitLoop(control.loop_region_id)
        if control and control.kind == "conditional_branch":
            branches = defaultdict(list)
            if self.index.values.bound_axis_ids((control.condition_expr_id,)).intersection(self.thread_axes):
                for lane in participants:
                    taken = bool(self.exact(control.condition_expr_id, region_id,
                        {**coordinates, **dict(zip(self.thread_axes, lane))}))
                    branches[taken].append(lane)
            else:
                branches[bool(self.exact(control.condition_expr_id, region_id, coordinates))] = participants
            for taken, members in branches.items():
                target = control.true_region_id if taken else control.false_region_id
                if target:
                    self.walk(target, {**coordinates, **dict(zip(self.thread_axes, members[0]))}, tuple(members))
            return
        axis = self.index.axes.get(region.loop_axis_id)
        if axis and axis.kind in {"serial", "unrolled"}:
            query = self.bound.at_axis_values(coordinates).with_finite_state(self.state.view())
            _, start, count, root = self.bounds.resolve(region, query)
            if root and self.index.values.bound_axis_ids((root,)).intersection(self.thread_axes):
                for lane in participants:
                    other = self.bounds.resolve(region, query.at_axis_values(dict(zip(self.thread_axes, lane))))
                    if other[1:3] != (start, count):
                        raise ValueError("cta_census_nonuniform_actor_loop:" + axis.id)
            self.loop_stack.append(region_id)
            self.statistics['loop_visits'] += 1
            try:
                for value in range(start, start + count):
                    self.iterations += 1
                    if self.iterations > self.budget:
                        raise ValueError("cta_census_iteration_limit")
                    try:
                        for child in region.child_ids:
                            self.walk(child, {**coordinates, axis.id: value}, participants)
                    except _ExitLoop as signal:
                        if signal.region_id != region_id:
                            raise
                        break
            finally:
                self.loop_stack.pop()
            return
        operation = self.operations.get(region.operation_id)
        if operation is not None:
            phase = self.operation_phase.get(operation.id)
            if phase is None or self.phase_actors[phase] == self.actor:
                self.count_operation(operation, coordinates, participants)
                self.state.apply(operation, coordinates)
        for child in region.child_ids:
            self.walk(child, coordinates, participants)

    def actor_walk(self, actor, root, thread_axes, members, fragment_roots=()):
        if not members:
            return
        self.actor, self.thread_axes, self.members = actor, thread_axes, tuple(members)
        lane = dict(zip(thread_axes, members[0]))
        self.state = FiniteScalarState(self.bound, actor, thread_axes, members,
                                      expression_roots=self.bounds.expression_roots)
        self.loop_stack = []
        if not self.partitions or actor == "actor:generic":
            for rid in fragment_roots or (root,):
                self.walk(rid, lane, self.members)
            return
        for step in actor_execution_steps(self.semantic, self.source.graph,
                fragment_roots or (root,), state=self.state, index=self.index):
            if step.kind == "state_operation":
                self.state.apply(self.operations[step.source_id], lane)
            else:
                self.walk(step.source_id, lane, self.members)

    def row(self, coordinates):
        self.bound = self.query.at_axis_values(dict(coordinates))
        self.counts, self.iterations = Counter(), 0
        if not self.partitions or self.prelude_roots:
            axes = tuple(a for a in self.semantic.axes if a.kind == "thread_binding")
            if (not axes or any(type(a.extent) is not int or a.extent <= 0
                    or type(a.source.details.get('axis_min')) is not int for a in axes)
                    or prod(a.extent for a in axes) > 4096):
                raise ValueError("cta_census_thread_domain_unresolved")
            members = tuple(product(*(range(a.source.details['axis_min'], a.source.details['axis_min'] + a.extent)
                                      for a in axes)))
            self.actor_walk("actor:generic", self.semantic.root_region_id, tuple(a.id for a in axes), members,
                            fragment_roots=self.prelude_roots)
        if self.partitions:
            for op in self.entries:
                if (self.index.branch_conditions[op.region_id]
                        or any(self.index.regions[r].loop_axis_id in self.time_axes
                               for r in self.index.ancestor_ids[op.region_id])):
                    raise ValueError("cta_census_nonentry_generic_work:" + op.id)
                self.count_operation(op, {}, (), entry=True)
            from tilesight_for_tilelang.model.graph.partition import ordered_actor_fragments
            for fragments in ordered_actor_fragments(self.semantic, self.partitions):
                partition = fragments[0]
                domain = partition_thread_coordinates(self.semantic, partition, self.bound, index=self.index)
                if domain is None or any(partition_thread_coordinates(
                        self.semantic, p, self.bound, index=self.index) != domain for p in fragments):
                    raise ValueError("cta_census_actor_domain_unresolved:" + partition.actor_key)
                self.actor_walk(partition.actor_key, partition.region_id, *domain,
                                fragment_roots=tuple(p.region_id for p in fragments))
        phase_counts = []
        for phase, operations in self.phase_operations.items():
            counts = {self.counts[op] for op in operations}
            if len(counts) != 1:
                raise ValueError("cta_census_merged_phase_counts_differ:" + phase)
            phase_counts.append((phase, counts.pop()))
        totals = tuple(sum(self.counts[op] * values[i] for op, values in self.amounts.items()) for i in range(3))
        self.statistics['iterations'] += self.iterations
        return CTAWorkCount(coordinates, tuple(sorted(phase_counts)), *totals)


def count_source_cta_work(source, *, work, resolver=None, max_ctas=4096, max_iterations_per_cta=1_000_000):
    """Select the largest compute amount, not the slowest measured CTA."""
    rows, unresolved, selected = [], [], None
    counter = None
    axes = tuple(sorted((a for a in source.bundle.semantic.axes if a.kind == "block_binding"), key=lambda a: a.id))
    time_axes = tuple(sorted(a.id for a in source.bundle.semantic.axes if a.kind in {"serial", "unrolled"}))
    try:
        if any(type(a.extent) is not int or a.extent <= 0 or type(a.source.details.get('axis_min')) is not int for a in axes):
            raise ValueError("cta_census_block_domain_unresolved")
        count = prod(a.extent for a in axes)
        if count > max_ctas:
            raise ValueError("cta_census_cta_limit")
        launch = source.bundle.semantic.launch
        if launch is None or prod(launch.grid) != count:
            raise ValueError("cta_census_launch_domain_mismatch")
        counter = _Census(source, work, resolver, max_iterations_per_cta)
        for values in product(*(range(a.source.details['axis_min'], a.source.details['axis_min'] + a.extent) for a in axes)):
            rows.append(counter.row(tuple(zip((a.id for a in axes), values))))
        selected = min(rows, key=lambda row: (-row.compute_flops, row.coordinates)).coordinates
    except (KeyError, ValueError) as exc:
        unresolved.append(str(exc))
    assumptions = ["same pipeline structure across CTAs; compute and memory Work vary in the same direction",
                   "representative selected by maximum compute FLOPs; not a proof of maximum latency",
                   "logical access demand is not cache-adjusted DRAM traffic"]
    if rows and not unresolved and max(row.compute_flops for row in rows) == 0:
        assumptions.append("zero_compute_selection: lexicographically first CTA")
    return SourceCTAWorkCensus(content_digest(source.bundle.semantic), content_digest(source.graph), content_digest(work),
        None if counter is None else counter.bounds.quantity_context_digest, time_axes, tuple(rows), selected,
        "incomplete" if unresolved else "complete", tuple(unresolved), tuple(assumptions),
        () if counter is None else tuple(sorted(counter.statistics.items())))
