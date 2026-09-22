"""Singleton CTA partitions with reusable per-occurrence Work, never costs.

Only quantity/participation roots are evaluated. Matrix values and address
contents are not interpreted; the separate access proofs retain their owners.
"""
from collections import Counter
from itertools import product
from math import prod

from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.contracts.source.cta_execution import (
    CTAExecutionGroup, CTAPhaseWorkProof, SourceExecutionPartition,
)
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.values.resolver import WorkloadValueResolver
from tilesight_for_tilelang.model.values.finite_state import finite_state_queries


class _WorkConditions:
    def __init__(self, source, resolver=None):
        from .cta_execution import _Dependencies

        self.source = source
        self.semantic = source.bundle.semantic
        self.index = SourceSemanticIndex(self.semantic)
        self.query = resolver or self.index.quantity_resolver or WorkloadValueResolver(self.semantic)
        if self.query.semantic is not self.semantic:
            raise ValueError("CTA work resolver source identity mismatch")
        self.dependencies = _Dependencies(self.semantic, self.query)
        self.time_axes = tuple(sorted(a.id for a in self.semantic.axes if a.kind in {"serial", "unrolled"}))
        self.context_axes = set(self.time_axes) | {a.id for a in self.semantic.axes if a.kind == "block_binding"}
        self.conditions = {}
        self.constants = {}
        self.errors = set()
        operations = {o.region_id: o for o in self.semantic.operations}
        buffers = {b.id: b for b in self.semantic.buffers}
        domains = {d.id: d for d in self.semantic.domains}
        calls = {c.id: c for c in self.semantic.calls}
        for phase in source.graph.phases:
            conditions, constants = [], []
            axis_ids = set()
            for region_id in phase.semantic_region_ids:
                operation = operations.get(region_id)
                if operation is None:
                    continue
                constants.append((operation.id, operation.kind))
                domain = domains.get(operation.domain_id)
                if domain:
                    axis_ids.update(domain.axis_ids)
                    shape_roots = domain.source.details.get("shape_expr_ids", ())
                    for i, value in enumerate(domain.shape):
                        self.add(conditions, constants, f"{domain.id}.shape[{i}]",
                                 shape_roots[i] if i < len(shape_roots) else None, value, region_id)
                for ancestor in self.index.ancestor_ids[region_id]:
                    axis = self.index.regions[ancestor].loop_axis_id
                    if axis:
                        axis_ids.add(axis)
                for access_id in operation.access_ids:
                    access = self.index.accesses[access_id]
                    buffer = buffers[access.buffer_id]
                    constants.append((access.id, access.access_kind, buffer.dtype))
                    axis_ids.update(access.enclosing_axis_ids)
                    refs = access.source.details.get("region_shape_expr_ids", ())
                    for i, value in enumerate(access.region_shape):
                        self.add(conditions, constants, f"{access.id}.shape[{i}]",
                                 refs[i] if i < len(refs) else None, value, region_id)
                    if access.predicate_expr_id:
                        self.add(conditions, constants, access.id + ".predicate",
                                 access.predicate_expr_id, None, region_id)
                if operation.primitive_payload:
                    call = calls.get(operation.call_occurrence_id)
                    numeric = operation.kind in {"arithmetic", "elementwise"} or (
                        call is not None and set(call.effect_set) <= {"pure_arithmetic", "conversion", "sfu"})
                    for argument in operation.primitive_payload.arguments:
                        if argument.role in {"read", "write", "read_write", "value", "synchronization", "synchronization_attribute",
                                             "buffer", "buffer_region"}:
                            continue
                        if argument.role == "scalar" and numeric:
                            continue  # Numeric input, not the size of that computation.
                        if argument.role not in {"extent", "axis", "layout", "control", "dtype",
                                                  "instruction_family_intent", "reduction_kind", "literal"}:
                            self.errors.add("unknown_work_argument_role:" + operation.id + ":" + argument.role)
                            continue
                        label = operation.id + ".argument." + argument.name
                        if argument.value_expr_ids:
                            for i, root in enumerate(argument.value_expr_ids):
                                self.add(conditions, constants, label + f"[{i}]", root, argument.literal, region_id)
                        elif argument.literal is not None:
                            constants.append((label, argument.literal))
                        else:
                            self.errors.add("unresolved_work_argument:" + label)
            for axis_id in sorted(axis_ids):
                axis = self.index.axes.get(axis_id)
                if axis is None:
                    self.errors.add("unknown_work_axis:" + axis_id)
                    continue
                if axis.kind in {"serial", "unrolled", "block_binding"}:
                    continue
                self.add(conditions, constants, axis.id + ".extent",
                         axis.source.details.get("extent_expr_id"), axis.extent,
                         axis.source.details.get("quantity_region_id", self.semantic.root_region_id))
            self.conditions[phase.id] = tuple(conditions)
            self.constants[phase.id] = tuple(constants)

    def add(self, conditions, constants, label, root, expected, region):
        if root is None:
            if type(expected) not in {int, bool, str} or type(expected) is str:
                self.errors.add("unresolved_work_quantity:" + label)
            else:
                constants.append((label, expected))
            return
        try:
            axes, states, missing = self.dependencies.get(root)
        except (KeyError, ValueError) as exc:
            self.errors.add("invalid_work_quantity_reference:" + label + ":" + str(exc))
            return
        self.errors.update(missing)
        # Spatial predicates need a domain projection, not one arbitrarily
        # selected lane. This path does not invent such a projection.
        if axes - self.context_axes:
            self.errors.add("work_quantity_spatial_dependency:" + label)
        value = self.query.evaluate(root, region).exact
        expected = expected if type(expected) in {int, bool, str} else value
        contextual = bool(states or axes & self.context_axes)
        if not contextual and (type(value) not in {int, bool, str} or (expected is not None and value != expected)):
            self.errors.add("unresolved_static_work_quantity:" + label)
        conditions.append((label, root, expected, region, contextual))


def contextual_work_preconditions(source, *, resolver=None):
    return tuple(sorted(_WorkConditions(source, resolver).errors))


def _prove_work(conditions, plans):
    """Return one signature per actually used phase, or a specific failure."""
    from .pipeline import complete_source_phase_instances, project_source_event_phases

    signatures, participants, counts, dynamic = {}, {}, Counter(), set()
    for plan in plans:
        domains = {d.actor_id: d for d in plan.actor_domains}
        by_id = {a.id: a for a in plan.actions}
        projection = project_source_event_phases(conditions.source, plan)
        projection, coverage = complete_source_phase_instances(conditions.source, plan, projection)
        entries = {c.phase_id for c in coverage if c.disposition == "source_entry_operation"}
        query = conditions.query.at_axis_values(dict(plan.cta_coordinates))
        before = finite_state_queries(query, plan)
        for instance in projection.instances:
            if not instance.workload_owner:
                continue
            action = by_id.get(instance.id)
            phase = instance.source_phase_id
            if action is None:
                # Dominating generic entry Work has no actor before-state.
                # Only structural invariance is supported at this boundary.
                if phase not in entries:
                    raise ValueError("contextual_work_missing_action:" + phase)
                if any(c[-1] for c in conditions.conditions.get(phase, ())):
                    raise ValueError("contextual_entry_work_requires_execution_context:" + phase)
                participation = (instance.actor_id, "source_entry_operation")
            else:
                domain = domains[action.actor_id]
                members = action.participating_coordinates or domain.participating_coordinates
                participation = (action.actor_id, domain.axis_ids, tuple(sorted(members)))
                if set(members) != set(domain.participating_coordinates):
                    raise ValueError("contextual_work_participants_differ_from_static:" + phase)
            # Static per-phase Work uses the proved source actor domain. A
            # smaller subset needs its own quantity projection, not a new price.
            if phase in participants and participants[phase] != participation:
                raise ValueError("contextual_work_participants_vary:" + phase)
            participants[phase] = participation
            values = list(conditions.constants.get(phase, ()))
            roots = conditions.conditions.get(phase, ())
            occurrence_query = None
            for label, root, expected, region, contextual in roots:
                if contextual:
                    if occurrence_query is None:
                        bound = query.at_axis_values(dict(action.iteration_coordinates))
                        occurrence_query = before(action.id, bound)
                    value = occurrence_query.evaluate(root, region).exact
                    dynamic.add(phase)
                else:
                    value = conditions.query.evaluate(root, region).exact
                if type(value) not in {int, bool, str}:
                    raise ValueError("contextual_work_quantity_unresolved:" + label)
                if expected is None or value != expected:
                    raise ValueError("contextual_work_quantity_differs_from_static:" + label)
                values.append((label, value))
            signature = content_digest(tuple(values))
            if phase in signatures and signatures[phase] != signature:
                raise ValueError("contextual_work_quantity_varies:" + phase)
            signatures[phase] = signature
            counts[phase] += 1
    return tuple(CTAPhaseWorkProof(
        phase, tuple(sorted({r for _, r, _, _, _ in conditions.conditions.get(phase, ())})),
        "exact_occurrence_values" if phase in dynamic else "structural_invariance",
        signatures[phase], content_digest(participants[phase]), counts[phase],
    ) for phase in sorted(signatures))


def partition_contextual_cta_execution(source, plans, *, resolver=None, max_ctas=4096):
    """Consume complete plans once; singleton classes need no equivalence guess."""
    from .synchronization import validate_synchronization_plan
    from tilesight_for_tilelang.model.values.iteration import ContextualLoopBounds

    conditions = _WorkConditions(source, resolver)
    bounds = ContextualLoopBounds(source)
    quantity_digest = bounds.quantity_context_digest if bounds.contextual else None
    semantic = conditions.semantic
    domains, errors = [], set()
    for axis in semantic.axes:
        if axis.kind != "block_binding":
            continue
        start = axis.source.details.get("axis_min")
        if type(start) is not int or type(axis.extent) is not int or axis.extent <= 0:
            errors.add("nonfinite_block_domain:" + axis.id)
        else:
            domains.append((axis.id, start, axis.extent))
    domains = tuple(domains)
    count = prod(n for _, _, n in domains)
    if count > max_ctas:
        errors.add("cta_domain_enumeration_limit")
    launch = semantic.launch
    if (launch is None or any(type(n) is not int or n <= 0 for n in launch.grid)
            or prod(launch.grid) != count):
        errors.add("contextual_cta_launch_domain_mismatch")
    semantic_digest, graph_digest = content_digest(semantic), content_digest(source.graph)
    coordinates = tuple(p.cta_coordinates for p in plans)
    expected = set() if errors else {
        tuple(sorted(zip((a for a, _, _ in domains), values)))
        for values in product(*(range(start, start + n) for _, start, n in domains))}
    if (not plans or len(coordinates) != len(set(coordinates)) or set(coordinates) != expected):
        errors.add("contextual_cta_partition_coverage_failure")
    for plan in plans:
        if (plan.semantic_digest != semantic_digest or plan.bound_schedule_digest != graph_digest
                or not plan.finite_expansion_complete or plan.synchronization_status != "complete"):
            errors.add("contextual_cta_execution_proof_incomplete_or_stale")
            continue
        if plan.quantity_context_digest != quantity_digest:
            errors.add("contextual_cta_quantity_context_digest_mismatch")
            continue
        try:
            validate_synchronization_plan(plan)
        except (TypeError, ValueError) as exc:
            errors.add("invalid_contextual_cta_execution_proof:" + str(exc))
    proofs = ()
    if not errors and not conditions.errors:
        try:
            proofs = _prove_work(conditions, plans)
        except (KeyError, ValueError) as exc:
            conditions.errors.add(str(exc))
    plan_digests = tuple((p.cta_coordinates, content_digest(p)) for p in plans)
    groups = tuple(CTAExecutionGroup(
        "cta.execution." + str(i), p.cta_coordinates, (p.cta_coordinates,), 1,
        digest, (), ((semantic.root_region_id, (), digest),), (),
    ) for i, (p, (_, digest)) in enumerate(zip(plans, plan_digests))) if not errors else ()
    return SourceExecutionPartition(
        semantic_digest, graph_digest,
        content_digest({"parameters": conditions.query.parameters, "tensors": conditions.query.tensors,
                        "axis_values": conditions.query.axis_values}),
        content_digest(domains), domains, count, groups,
        "incomplete" if errors else "complete", "incomplete" if errors or conditions.errors else "complete",
        tuple(sorted(errors)), (), (), (), (), (),
        "requires_member_work_proof" if conditions.errors or errors else "context_invariant_per_occurrence_work",
        work_context_unresolved=tuple(sorted(conditions.errors)),
        scope="one complete finite source execution per CTA; no equivalence merging",
        statistics=(("execution_plans", len(plans)),),
        externally_iterated_axis_ids=conditions.time_axes,
        execution_plan_digests=plan_digests, phase_work_proofs=proofs,
    )
