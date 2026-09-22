"""Classify finite CTAs by a source control skeleton without expanding events.

Block-independent subtrees are retained as complete symbolic source programs.
Equal selected programs preserve the same scalar state transitions inductively;
this proof never resets state or evaluates matrix values to invent a schedule.
"""

from collections import defaultdict
from itertools import product
from math import prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.cta_execution import (
    CTAControlSelection,
    CTAExecutionGroup,
    SourceExecutionPartition,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.queries.values import SemanticValueIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver


class _Dependencies:
    def __init__(self, semantic, resolver):
        self.resolver = resolver
        self.root_region_id = semantic.root_region_id
        self.expressions = {e.id: e for e in semantic.expressions}
        self.values = SemanticValueIndex(semantic)
        self.accesses = {a.id: a for a in semantic.accesses}
        self.buffers = {b.id: b for b in semantic.buffers}
        self.writers = defaultdict(list)
        self.cache = {}
        for access in semantic.accesses:
            if access.access_kind != "read":
                self.writers[access.buffer_id].append(access)

    def get(self, root):
        if root in self.cache:
            return self.cache[root]
        pending, seen, axes, states, unresolved = [root], set(), set(), set(), set()
        while pending:
            eid = pending.pop()
            if eid in seen:
                continue
            seen.add(eid)
            expr = self.expressions.get(eid)
            if expr is None:
                unresolved.add("unknown_expression:" + eid)
                continue
            axis = expr.source.details.get("bound_axis_fact_id")
            if axis:
                axes.add(axis)
            if expr.expression_class == "unknown":
                unresolved.add("unknown_structural_expression:" + eid)
            if (
                expr.expression_class == "reference"
                and not axis
                and not expr.operand_ids
                and not expr.definition_id
                and self.resolver.evaluate(eid, self.root_region_id).exact is None
            ):
                unresolved.add("unbound_structural_reference:" + eid)
            pending.extend(self.values.children(eid))
            if not expr.access_leaf_id:
                continue
            access = self.accesses[expr.access_leaf_id]
            pending.extend(access.index_root_ids)
            buffer = self.buffers[access.buffer_id]
            if buffer.scope == "barrier":
                continue  # Handle identity is static; its slot indices are not.
            scalar = (
                buffer.scope in {"local", "register", "scalar_state"}
                and buffer.dtype.startswith(("int", "uint", "bool"))
                and all(type(n) is int for n in buffer.shape)
                and prod(buffer.shape) == 1
            )
            if scalar:
                states.add(buffer.id)
                writers = self.writers[buffer.id]
                if not writers:
                    unresolved.add("uninitialized_structural_scalar:" + buffer.id)
                for writer in writers:
                    pending.extend(writer.index_root_ids)
                    if writer.access_kind != "write" or not writer.value_root_id:
                        unresolved.add(
                            "unsupported_structural_scalar_write:" + writer.id
                        )
                    else:
                        pending.append(writer.value_root_id)
            elif buffer.id not in self.resolver.tensors:
                unresolved.add("unproved_structural_data_read:" + access.id)
        value = frozenset(axes), frozenset(states), tuple(sorted(unresolved))
        self.cache[root] = value
        return value


def partition_source_cta_execution(
    source_dag,
    *,
    resolver=None,
    synchronization_plans=None,
    max_ctas=4096,
    max_skeleton_steps=1_000_000,
):
    """Prove a finite structural partition; cost reuse is a separate obligation.

    Only loops on paths to block-dependent branches are enumerated. All other
    subtrees retain their complete source identity and fixed temporal bounds.
    Unsupported state-dependent block guards or block-dependent synchronization
    values return an explicit incomplete partition, never a guessed class.
    """
    if synchronization_plans is not None:
        from .contextual_cta import partition_contextual_cta_execution

        return partition_contextual_cta_execution(
            source_dag, tuple(synchronization_plans), resolver=resolver, max_ctas=max_ctas)
    semantic = source_dag.bundle.semantic
    index = SourceSemanticIndex(semantic)
    resolver = resolver or index.quantity_resolver or WorkloadValueResolver(semantic)
    if resolver.semantic is not semantic:
        raise ValueError("CTA partition resolver source identity mismatch")
    semantic_digest = content_digest(semantic)
    schedule_digest = content_digest(source_dag.graph)
    context_digest = content_digest(
        {
            "parameters": resolver.parameters,
            "tensors": resolver.tensors,
            "axis_values": resolver.axis_values,
        }
    )
    block_axes = tuple(a for a in semantic.axes if a.kind == "block_binding")
    block_ids = {a.id for a in block_axes}
    domains, bounds, errors = [], [], []
    steps = 0
    for axis in block_axes:
        start = axis.source.details.get("axis_min")
        if type(start) is not int or type(axis.extent) is not int or axis.extent <= 0:
            errors.append("nonfinite_block_domain:" + axis.id)
        else:
            domains.append((axis.id, start, axis.extent))
    if resolver.axis_values:
        errors.append("partition_requires_unselected_source_axis_context")
    domains = tuple(domains)
    cta_count = prod(n for _, _, n in domains) if len(domains) == len(block_axes) else 0
    if cta_count > max_ctas:
        errors.append("cta_domain_enumeration_limit")
    grid_digest = content_digest(domains)
    dependencies = _Dependencies(semantic, resolver)
    guards, critical_states, work_roots, address_roots = {}, set(), set(), set()
    block_work, block_address = set(), set()
    work_unresolved = set()

    def synchronization_errors(root, missing):
        # A direct typed handle is a symbolic source operand, not a numeric
        # token value. Preserve its expression identity in the source program;
        # computed handles and their slot/address dependencies remain checked.
        expression = index.expressions[root]
        ignored = (
            "unbound_structural_reference:" + root
            if expression.dtype == "handle"
            and expression.expression_class == "reference"
            else None
        )
        return tuple(reason for reason in missing if reason != ignored)

    def finish(groups=()):
        complete = not errors
        return SourceExecutionPartition(
            semantic_digest,
            schedule_digest,
            context_digest,
            grid_digest,
            domains,
            cta_count,
            tuple(groups),
            "complete" if complete else "incomplete",
            "complete" if complete else "incomplete",
            tuple(sorted(set(errors))),
            tuple(sorted(guards)),
            tuple(bounds),
            tuple(
                sorted(
                    a.id for bid in critical_states for a in dependencies.writers[bid]
                )
            ),
            tuple(sorted(block_work)),
            tuple(sorted(block_address)),
            "requires_member_work_proof"
            if block_work or work_unresolved
            else "block_invariant_declared_work_quantities",
            work_context_unresolved=tuple(sorted(work_unresolved)),
            statistics=(("skeleton_region_visits", steps),),
        )

    for loop in semantic.loops:
        axis = index.axes.get(loop.axis_id)
        if axis is None or axis.kind not in {"serial", "unrolled"}:
            continue
        start = axis.source.details.get("axis_min")
        if (
            type(start) is not int
            or type(axis.extent) is not int
            or type(loop.trip_count) is not int
            or axis.extent != loop.trip_count
        ):
            errors.append("nonconstant_time_axis:" + axis.id)
        else:
            bounds.append((axis.id, start, axis.extent))
    for axis in semantic.axes:
        if axis.kind in {"serial", "unrolled"} and axis.id not in {
            a for a, _, _ in bounds
        }:
            errors.append("unproved_time_axis_bound:" + axis.id)
        elif (
            axis.kind not in {"block_binding", "serial", "unrolled"}
            and type(axis.extent) is not int
        ):
            work_unresolved.add("unresolved_spatial_axis_extent:" + axis.id)
    for control in semantic.controls:
        if control.kind in {"persistent_break", "loop_control", "unknown_control"}:
            errors.append("unsupported_execution_control:" + control.id)
        if control.condition_expr_id:
            axes, states, missing = dependencies.get(control.condition_expr_id)
            errors.extend(missing)
            critical_states.update(states)
            if axes & block_ids:
                if control.kind != "conditional_branch" or states:
                    errors.append("state_dependent_block_control:" + control.id)
                else:
                    guards[control.id] = control
        for root in (
            *control.token_expr_ids,
            *(
                (control.work_assignment_expr_id,)
                if control.work_assignment_expr_id
                else ()
            ),
        ):
            axes, states, missing = dependencies.get(root)
            errors.extend(synchronization_errors(root, missing))
            critical_states.update(states)
            if axes & block_ids:
                errors.append(
                    "block_dependent_synchronization_value:" + control.id + ":" + root
                )
    for region in semantic.regions:
        if region.predicate_expr_id:
            control = index.controls.get(region.control_id)
            accounted = (
                control is not None
                and control.condition_expr_id == region.predicate_expr_id
            ) or any(
                root == region.predicate_expr_id
                for root, _ in index.branch_conditions[region.id]
            )
            if not accounted:
                errors.append("unsupported_region_execution_predicate:" + region.id)
    for operation in semantic.operations:
        if not operation.primitive_payload:
            continue
        for argument in operation.primitive_payload.arguments:
            if argument.role in {"synchronization", "synchronization_attribute"}:
                for root in argument.value_expr_ids:
                    axes, states, missing = dependencies.get(root)
                    errors.extend(synchronization_errors(root, missing))
                    critical_states.update(states)
                    if axes & block_ids:
                        errors.append(
                            "block_dependent_synchronization_value:"
                            + operation.id
                            + ":"
                            + root
                        )
            elif argument.role not in {"read", "write", "read_write"}:
                work_roots.update(argument.value_expr_ids)
    for access in semantic.accesses:
        address_roots.update(access.index_root_ids)
        work_roots.update(
            root
            for root in access.source.details.get("region_shape_expr_ids", ())
            if root
        )
        if any(
            type(n) is not int for n in access.region_shape
        ) and not access.source.details.get("region_shape_expr_ids"):
            work_unresolved.add("unresolved_access_shape:" + access.id)
        if access.predicate_expr_id:
            work_roots.add(access.predicate_expr_id)
    for root in work_roots:
        axes, _, missing = dependencies.get(root)
        work_unresolved.update(missing)
        if axes & block_ids:
            block_work.add(root)
    for root in address_roots:
        axes, _, _ = dependencies.get(root)
        if axes & block_ids:
            block_address.add(root)
    for bid in critical_states:
        # State initialization/update programs must not consume a CTA value.
        # Execution guards are accounted for separately by the selected program.
        for access in dependencies.writers[bid]:
            for root in (
                *access.index_root_ids,
                *((access.value_root_id,) if access.value_root_id else ()),
            ):
                if dependencies.get(root)[0] & block_ids:
                    errors.append(
                        "block_dependent_structural_state_update:" + access.id
                    )
        owners = {a: o.region_id for o in semantic.operations for a in o.access_ids}
        initial = min(
            dependencies.writers[bid],
            key=lambda a: index.preorder.get(owners.get(a.id), 10**9),
            default=None,
        )
        if (
            initial is None
            or not initial.value_root_id
            or bid in dependencies.get(initial.value_root_id)[1]
        ):
            errors.append("unproved_structural_scalar_initialization:" + bid)
    if errors:
        return finish()

    relevant = set()
    for control in guards.values():
        relevant.update(index.ancestor_ids[control.region_id])
    fragments = {
        region.id: content_digest(
            (semantic_digest, region.id, "complete_source_subtree")
        )
        for region in semantic.regions
    }
    grouped = {}
    for values in product(
        *(range(start, start + count) for _, start, count in domains)
    ):
        coordinate = tuple(
            (axis, value) for (axis, _, _), value in zip(domains, values)
        )
        query = resolver.at_axis_values(dict(coordinate))
        selections, programs, skeleton = [], [], []

        def walk(
            region_id,
            iterations,
            *,
            query=query,
            selections=selections,
            programs=programs,
            skeleton=skeleton,
        ):
            nonlocal steps
            steps += 1
            if steps > max_skeleton_steps:
                raise ValueError("cta_control_skeleton_limit")
            region = index.regions[region_id]
            if region_id not in relevant:
                programs.append((region_id, iterations, fragments[region_id]))
                skeleton.append(("program", region_id, iterations))
                return
            control = index.controls.get(region.control_id)
            if control and control.id in guards:
                value = (
                    query.at_axis_values(dict(iterations))
                    .evaluate(control.condition_expr_id, region_id)
                    .exact
                )
                if type(value) not in (bool, int):
                    raise ValueError("block_control_value_unresolved:" + control.id)
                selected = control.true_region_id if value else control.false_region_id
                selections.append(
                    CTAControlSelection(control.id, iterations, bool(value), selected)
                )
                skeleton.append(
                    ("selection", control.id, iterations, bool(value), selected)
                )
                if selected:
                    walk(selected, iterations)
                return
            axis = index.axes.get(region.loop_axis_id)
            if axis and axis.kind in {"serial", "unrolled"}:
                skeleton.append(("loop", axis.id, iterations, axis.extent))
                for value in range(
                    axis.source.details["axis_min"],
                    axis.source.details["axis_min"] + axis.extent,
                ):
                    for child in region.child_ids:
                        walk(child, (*iterations, (axis.id, value)))
                return
            # Independent thread/data choices remain the same symbolic program
            # across CTAs. Both branches are inspected to compare their nested
            # block-control behavior; no actor work is duplicated or executed.
            skeleton.append(("region", region_id, iterations))
            for child in region.child_ids:
                walk(child, iterations)

        try:
            walk(semantic.root_region_id, ())
        except ValueError as exc:
            errors.append(str(exc))
            return finish()
        signature = content_digest((semantic_digest, schedule_digest, tuple(skeleton)))
        if signature not in grouped:
            counts = defaultdict(lambda: [0, 0])
            for selection in selections:
                counts[selection.control_id][0 if selection.taken else 1] += 1
            grouped[signature] = [
                [],
                tuple(selections),
                tuple(programs),
                tuple(
                    (control, true, false)
                    for control, (true, false) in sorted(counts.items())
                ),
            ]
        grouped[signature][0].append(coordinate)
    groups = tuple(
        CTAExecutionGroup(
            "cta.execution." + str(i),
            members[0],
            tuple(members),
            len(members),
            signature,
            selections,
            programs,
            counts,
        )
        for i, (signature, (members, selections, programs, counts)) in enumerate(
            grouped.items()
        )
    )
    all_members = tuple(
        member for group in groups for member in group.member_coordinates
    )
    if len(all_members) != cta_count or len(set(all_members)) != cta_count:
        errors.append("cta_partition_coverage_failure")
    return finish(groups)


def check_contextual_work_preconditions(source_dag, *, resolver=None):
    """Cheap quantity checks only; success does not prove execution invariance."""
    from .contextual_cta import contextual_work_preconditions

    return contextual_work_preconditions(source_dag, resolver=resolver)
