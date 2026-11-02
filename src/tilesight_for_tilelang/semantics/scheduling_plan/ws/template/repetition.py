"""Plan actual owner multiplicity; compose only explicitly ordered owners."""
from collections import Counter
from .contracts import RepeatOwner, RepetitionPlan


def plan_repetition(population):
    inventory = {o.owner_id:o for o in population.owners}
    if len(inventory) != len(population.owners):
        raise ValueError('duplicate task owner')
    roots = [o.owner_id for o in population.owners if o.parent_ref is None]
    if len(roots) != 1:
        raise ValueError('one population root required')
    children = {identity:[] for identity in inventory}
    for owner in population.owners:
        if owner.parent_ref is not None:
            if owner.parent_ref not in children:
                raise ValueError('unknown parent task owner')
            children[owner.parent_ref].append(owner.owner_id)
        if len(set(owner.coordinates)) != len(owner.coordinates):
            raise ValueError('duplicate owned task coordinate')
    result, visiting = {}, set()

    def visit(identity, parent_count):
        if identity in visiting or identity in result:
            raise ValueError('task owner hierarchy is cyclic or repeated')
        visiting.add(identity)
        owner = inventory[identity]
        issues = []
        if owner.parent_ref is None:
            if owner.coordinates != ((),):
                raise ValueError('population root must be one empty coordinate')
            count = 1
        else:
            parents = inventory[owner.parent_ref].coordinates
            counts = Counter(c[:-1] for c in owner.coordinates)
            if any(c[:-1] not in parents for c in owner.coordinates):
                issues.append('task_owner_parent_coordinate_missing')
            values = {counts[p] for p in parents}
            count = next(iter(values)) if len(values) == 1 and not issues else 0 if not parents and not counts else None
            if count is None:
                issues.append('task_repetition_mapping_pending')
        execution_count = parent_count * count if parent_count is not None and count is not None else None
        if execution_count is not None and execution_count != len(owner.coordinates):
            issues.append('task_repetition_count_mismatch')
        result[identity] = RepeatOwner(identity, owner.parent_ref, count, len(owner.coordinates),
                                      execution_count, tuple(children[identity]), tuple(issues))
        for child in children[identity]: visit(child, execution_count)
        visiting.remove(identity)

    visit(roots[0], 1)
    if result.keys() != inventory.keys():
        raise ValueError('unreachable task owner')
    return RepetitionPlan(roots[0], tuple(result.values()), population.issues)


def bind_repetition(plan, owner_ref, *, before=None, after=None, ordered_children=None):
    """Build common Region nodes from one explicitly ordered ownership subtree.

    This is a repetition skeleton, not a WS scheduler. Sibling role owners are
    unordered: the caller must explicitly select their semantic composition.
    No default iteration over the owner's child list is allowed.
    """
    from ...composition.program_table.contracts import Region
    owners = {o.owner_id:o for o in plan.owners}
    before, after, order = dict(before or {}), dict(after or {}), dict(ordered_children or {})
    if plan.status != 'complete':
        raise ValueError('incomplete task repetition plan')
    if (before.keys() | after.keys() | order.keys()) - owners.keys():
        raise ValueError('unknown owner in repetition placement')
    visited = set()

    def visit(identity):
        owner = owners[identity]
        visited.add(identity)
        children = tuple(order.get(identity, ()))
        if set(children) != set(owner.child_refs) or len(children) != len(owner.child_refs):
            raise ValueError('explicit child composition required')
        content = (*before.get(identity, ()), *(visit(c) for c in children), *after.get(identity, ()))
        body = Region(identity + ':body', 'sequence', content)
        return Region(identity + ':repeat', 'loop', (body,), trip_count=owner.local_count)

    result = visit(owner_ref)
    if (before.keys() | after.keys() | order.keys()) - visited:
        raise ValueError('repetition placement outside selected subtree')
    return result
