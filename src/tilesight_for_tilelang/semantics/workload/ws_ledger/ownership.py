"""Consume P1 source/task ownership; never infer phases from operation names."""


def ownership(scope):
    roles = {r.role_ref: r for c in scope.persistent_candidates for r in c.roles}
    phases = {}
    for role in roles.values():
        phases.update((ref, 'setup') for ref in role.setup_refs)
        phases.update((ref, 'finalization') for ref in role.finalization_refs)
        for region in role.regions:
            phases.update((ref, region.phase) for ref in region.operation_refs)
    result = {}
    for op in scope.operations:
        role = roles.get(op.role_ref)
        axes = tuple(a for a in role.task_axes if len(op.site.occurrence) > len(a.occurrence)
                     and op.site.occurrence[:len(a.occurrence)] == a.occurrence) if role else ()
        phase = phases.get(op.instance_id)
        if role and phase == 'body' and op.site.occurrence == getattr(role, 'inner_occurrence', None):
            phase = 'loop_header'
        result[op.instance_id] = (axes, phase)
    return result


def owned_tasks(scope, axes):
    if not axes:
        return ((),), ()
    view = scope.persistent_normalization
    if view is None or view.status != 'prepared':
        return (), ('owned_task_view_unavailable',)
    nodes = {}
    def visit(node):
        nodes[node.node_id] = node
        for _, child in node.children:
            visit(child)
    visit(scope.root)
    last = axes[-1]
    tasks = set()
    for _, source, bindings, lo, count in view.task_axes:
        if nodes[source].occurrence != last.occurrence:
            continue
        parents = dict(bindings)
        if any(a.source_ref not in parents for a in axes[:-1]):
            return (), ('owned_task_parent_coordinate_missing',)
        prefix = tuple(parents[a.source_ref] for a in axes[:-1])
        tasks.update(prefix+(k,) for k in range(lo, lo+count))
    # No generated owned-axis record is legitimate only for an empty ancestor
    # domain, not evidence that a conditionally missing source has zero work.
    if not tasks and not any(n == 0 and nodes[s].occurrence in {a.occurrence for a in axes}
                             for _, s, _, _, n in view.task_axes):
        return (), ('owned_task_domain_unresolved',)
    return tuple(sorted(tasks)), ()
