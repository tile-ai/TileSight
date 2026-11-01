"""Describe nested, barrier-connected task candidates without changing P1.

Neither loop names nor equal counts establish task equivalence. The report
retains the source tree's region references; its order is lexical, not a new
execution dependency between participant or conditional arms.
"""
from .contracts import TaskAxis, TaskRegion, RoleTask, PersistentCandidate


def _within(path, parent):
    return path[:len(parent)] == parent


def identify_candidates(scope, source_nodes):
    source_nodes = tuple(source_nodes)
    loops = {l.loop_ref: l for l in scope.loops}
    roles = {r.role_ref: r for r in scope.roles}
    operations = tuple(scope.operations)
    # This is source traversal order, never an implicit actor ordering.
    order = {n.occurrence: i for i, n in enumerate(source_nodes)}
    fragments = {r.role_ref: _fragment_paths(scope, r) for r in scope.roles}

    def condition_path(path):
        guards = []
        for n in source_nodes:
            fact = n.execution_condition or n.participation or n.branch
            if fact is None or n.occurrence == path or not _within(path, n.occurrence):
                continue
            label = next((label for label, child in n.children
                          if _within(path, child.occurrence)), None)
            if label in ('then', 'else'):
                kind = 'participant' if n.participation is not None else 'execution'
                guards.append((n.occurrence, label == 'then', kind, fact.condition.value))
        return tuple(guards)
    result = []

    for group in scope.handoff_groups:
        selected, issues = [], []
        nested = False
        for role_ref in group.role_refs:
            role = roles[role_ref]
            owned = [loops[r] for r in group.loop_refs
                     if r in loops and loops[r].role_ref == role_ref
                     and loops[r].activation != 'inactive']
            leaves = [l for l in owned if not any(
                q.loop_ref != l.loop_ref and _within(q.occurrence, l.occurrence)
                for q in owned)]
            if len(leaves) != 1:
                issues.append((role_ref, 'inner_handoff_loop_not_unique'))
                continue
            inner = leaves[0]
            ancestors = [n for n in source_nodes
                if n.loop is not None and n.loop.execution == 'temporal'
                and n.occurrence != inner.occurrence
                and _within(inner.occurrence, n.occurrence)
                and any(_within(n.occurrence, p)
                        for p in fragments[role_ref])]
            ancestors.sort(key=lambda n: len(n.occurrence))
            if not ancestors:
                issues.append((role_ref, 'no_enclosing_task_axis'))
                continue
            nested = True
            axes = tuple(TaskAxis(n.occurrence, n.source.node_id,
                next((l.loop_ref for l in owned if l.occurrence == n.occurrence), None),
                n.loop.variable, n.loop.minimum.value, n.loop.extent.value)
                for n in ancestors)
            outer = ancestors[0]
            refs = [o for o in operations if o.role_ref == role_ref]
            setup = tuple(o.instance_id for o in refs
                if not _within(o.site.occurrence, outer.occurrence)
                and order[o.site.occurrence] < order[outer.occurrence])
            final = tuple(o.instance_id for o in refs
                if not _within(o.site.occurrence, outer.occurrence)
                and order[o.site.occurrence] > order[outer.occurrence])
            regions = []
            conditions = condition_path(inner.occurrence)
            inner_arms = {p: polarity for p, polarity, _, _ in conditions}

            def region(node, phase, ids):
                guards = condition_path(node.occurrence)
                if any(p in inner_arms and polarity != inner_arms[p]
                       for p, polarity, _, _ in guards):
                    phase = 'alternative'
                repeats = tuple(a.occurrence for a in axes
                    if a.occurrence != node.occurrence and _within(node.occurrence, a.occurrence))
                return TaskRegion(node.occurrence, node.kind, phase, ids, repeats, guards)

            def regions_at(node):
                # Preserve each maximal prefix/body/suffix subtree. Wrappers
                # leading to the inner loop are split recursively, not erased.
                path = node.occurrence
                if path == inner.occurrence:
                    phase = 'body'
                elif _within(inner.occurrence, path):
                    own = tuple(o.instance_id for o in refs if o.site.occurrence == path)
                    if own:
                        regions.append(region(node, 'envelope_control', own))
                    for _, child in node.children:
                        regions_at(child)
                    return
                else:
                    phase = 'prefix' if order[path] < order[inner.occurrence] else 'suffix'
                ids = tuple(o.instance_id for o in refs if _within(o.site.occurrence, path))
                regions.append(region(node, phase, ids))

            regions_at(outer)
            selected.append(RoleTask(role_ref, role.source_role_ref, axes,
                inner.loop_ref, inner.occurrence, tuple(regions), tuple(conditions), setup, final))

        # A nested tree alone is not an association. Existing handoff groups
        # retain addressed cross-role links, and incomplete groups stay local.
        if nested and len(group.role_refs) >= 2 and group.association_indices:
            if len(selected) != len(group.role_refs):
                issues.append((group.group_id, 'incomplete_role_task_inventory'))
            result.append(PersistentCandidate(scope.scope_id + ':persistent:' + str(len(result)),
                group.group_id, tuple(selected), group.association_indices,
                'incomplete_candidate' if issues else 'structural_candidate', tuple(issues)))
    return tuple(result)


def _fragment_paths(scope, role):
    """Prepared IDs can change; source occurrences remain the ownership key."""
    fragments = set(role.fragment_refs)
    def walk(n):
        if n.node_id in fragments:
            yield n.occurrence
        for _, c in n.children:
            yield from walk(c)
    return tuple(walk(scope.root))
