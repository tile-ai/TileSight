"""Ordered actor fragments and private-state updates; never duplicate Work."""

from dataclasses import dataclass

from tilesight_for_tilelang.contracts.relations import semantic_region_precedes
from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface


@dataclass(frozen=True)
class ActorExecutionStep:
    """A tree fragment to walk or a generic operation to apply to private state."""

    kind: str
    source_id: str


def is_metadata_control(control):
    """Catalogued control-only metadata; final phase coverage must verify zero Work."""
    if control is None or control.kind != "token":
        return False
    surface = resolve_call_surface(control.control_identity or "")
    return (surface is not None and set(surface.effect_set) == {"control"}
            and surface.synchronization_protocol == "synchronous")


def generic_prelude_regions(semantic, graph, fragment_roots, *, index=None):
    """Select maximal executable prefix roots without skipping control context.

    This is a view of the same tree, not a second loop interpreter. Independent
    synchronization controls are executable too. Non-prefix generic work remains
    the responsibility of the normal coverage check.
    """
    index = index or SourceSemanticIndex(semantic)
    roots = tuple(fragment_roots)
    if not roots:
        return ()
    owners = {}
    executable = set()
    for phase in graph.phases:
        for rid in phase.semantic_region_ids:
            region = index.regions[rid]
            if is_metadata_control(index.controls.get(region.control_id)):
                continue
            if region.operation_id or region.control_id:
                executable.add(rid)
                for ancestor in index.ancestor_ids[rid]:
                    owners.setdefault(ancestor, set()).add(phase.actor_id)
                owners.setdefault(rid, set()).add(phase.actor_id)
    result = []

    def visit(rid):
        region = index.regions[rid]
        if owners.get(rid) == {"actor:generic"} and all(
            semantic_region_precedes(semantic.regions, rid, root) for root in roots
        ):
            result.append(rid)
            return  # Antichain: never emit a child a second time.
        # These contexts must be included as a whole, never stripped from leaves.
        axis = index.axes.get(region.loop_axis_id)
        if region.control_id or axis and axis.kind in {"serial", "unrolled"}:
            return
        if rid in executable:
            return
        for child in region.child_ids:
            visit(child)

    visit(semantic.root_region_id)
    return tuple(result)


def actor_execution_steps(semantic, graph, fragment_roots, *, state, index=None):
    """Build a read-only view; consumers execute it lazily in this exact order.

    The scalar state's existing dependency closure determines relevance. A
    state-only step does not own a phase, transfer, synchronization or Work.
    Ancestor time loops and data guards cannot be skipped by this flat view.
    """
    index = index or SourceSemanticIndex(semantic)
    roots = tuple(fragment_roots)
    if not roots or len(set(roots)) != len(roots):
        raise ValueError("actor_execution_invalid_fragments")
    roots = tuple(sorted(roots, key=lambda r: index.preorder[r]))
    thread_ids = {a.id for a in semantic.axes if a.kind == "thread_binding"}

    def precedes(left, right):
        return semantic_region_precedes(semantic.regions, left, right)

    def outside_context(region_id, *, fragment):
        for ancestor in index.ancestor_ids[region_id]:
            if ancestor == region_id:
                continue
            region = index.regions[ancestor]
            axis = index.axes.get(region.loop_axis_id)
            if axis and axis.kind in {"serial", "unrolled"}:
                raise ValueError("actor_execution_ancestor_loop_unhandled:" + region_id)
            control = index.controls.get(region.control_id)
            if control and control.kind == "conditional_branch":
                refs = index.values.bound_axis_ids((control.condition_expr_id,))
                if not fragment or not refs or not refs <= thread_ids:
                    raise ValueError("actor_execution_ancestor_guard_unhandled:" + region_id)

    for root in roots:
        outside_context(root, fragment=True)
    if any(not precedes(left, right) for left, right in zip(roots, roots[1:])):
        raise ValueError("actor_execution_fragment_order_unproved")

    generic_regions = {r for p in graph.phases if p.actor_id == "actor:generic"
                       for r in p.semantic_region_ids}
    steps = [ActorExecutionStep("fragment", root) for root in roots]
    accesses = index.accesses
    for operation in semantic.operations:
        if operation.region_id not in generic_regions:
            continue
        tracked = any(d.id in state.definition_ids
                      for d in state.by_operation.get(operation.id, ())) or any(
            accesses[a].buffer_id in state.buffer_ids and accesses[a].access_kind != "read"
            for a in operation.access_ids)
        if not tracked:
            continue
        # Generic work after the actor has finished cannot initialize its past.
        if precedes(roots[-1], operation.region_id):
            continue
        outside_context(operation.region_id, fragment=False)
        if any(not (precedes(operation.region_id, root) or precedes(root, operation.region_id))
               for root in roots):
            raise ValueError("actor_execution_state_order_unproved:" + operation.id)
        steps.append(ActorExecutionStep("state_operation", operation.id))

    operations = {o.id: o for o in semantic.operations}

    def region(step):
        return step.source_id if step.kind == "fragment" else operations[step.source_id].region_id

    steps.sort(key=lambda step: index.preorder[region(step)])
    if any(not precedes(region(left), region(right)) for left, right in zip(steps, steps[1:])):
        raise ValueError("actor_execution_step_order_unproved")
    return tuple(steps)
