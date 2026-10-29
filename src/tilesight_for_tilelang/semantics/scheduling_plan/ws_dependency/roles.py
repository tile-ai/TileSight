"""Forward role issue and expression-value order over P1's prepared tree.

No memory relation or asynchronous completion is inferred in this stage.
"""
from dataclasses import replace
from ..pipeline_participants import IssueFrontier
from ...dependency_pass.geometry import subtract
from ...participant_domains import integer


def analyze_role_issue(scope, endpoints, edges):
    items = {e.endpoint_id: e for e in endpoints}
    loops = {l.loop_ref: l for l in scope.loops}
    findings = []

    def statement(node, role, frontier, conditional=False):
        own = [items[i] for i in node.operations
               if items[i].role_ref == role and items[i].disposition == 'active']
        if not own:
            return
        paths = {e.operation.site.expression_path: e for e in own}
        parents, children = {}, {e.endpoint_id: set() for e in own}
        for path, item in paths.items():
            candidates = [p for p in paths if len(p) < len(path) and path[:len(p)] == p]
            parent = paths[max(candidates, key=len)] if candidates else (
                paths.get(('store',)) if path == ('value',) else None)
            if parent is not None:
                parents[item.endpoint_id] = parent.endpoint_id
                children[parent.endpoint_id].add(item.endpoint_id)
                edges.add(item.endpoint_id, parent.endpoint_id, kind='expression_value',
                          evidence='captured operand path')
        entries = tuple(e.endpoint_id for e in own if not children[e.endpoint_id])
        exits = tuple(e.endpoint_id for e in own if e.endpoint_id not in parents)
        domain = own[0].operation.participants
        if domain is None:
            findings.append((node.node_id, 'issue_participant_domain_unavailable'))
            return
        # All subexpressions belong to this statement's captured participation.
        # Operand guards do not make every sibling execute unconditionally.
        conditional |= any(e.operation.operand_guards for e in own)
        if conditional:
            domain = replace(domain, definite=False, full_cta=False)
        frontier.statement(entries, exits, domain)

    def visit(node, role, frontier, conditional=False):
        if node.activation == 'inactive':
            return
        if node.kind == 'unresolved_loop':
            findings.append((node.node_id, 'issue_order_inside_unresolved_loop_pending'))
            return
        statement(node, role, frontier, conditional)
        if node.kind == 'role_loop':
            count = integer(loops[node.loop_ref].effective_extent)
            if count == 0:
                return
            # Loop bodies need their own frontier. Crossing the boundary only
            # records finite first/last issue relations, never completion.
            body = IssueFrontier(edges)
            for _, child in node.children:
                visit(child, role, body, conditional)
            if not body.first:
                return
            # Merge a loop's finite exits into the enclosing issue state while
            # preserving thread subdomains; empty-body threads retain old state.
            incoming = frontier.fork()
            first = list(frontier.first)
            for entries, domain in body.first:
                probe = incoming.fork()
                probe.statement(entries, (), domain)
                first.extend(probe.first[len(incoming.first):])
            # Exit candidates are alternatives, not sequential statements.
            # Remove only definitely overwritten incoming thread domains, then
            # keep the complete exit set without one exit erasing another.
            survivors = []
            for exits, prior in incoming.records:
                pieces = [prior.box]
                for _, domain in body.records:
                    if (count is not None and count > 0 and domain.definite
                            and prior.box is not None and domain.box is not None
                            and prior.frame == domain.frame
                            and len(prior.box.bounds) == len(domain.box.bounds)):
                        pieces = [part for old in pieces for part in subtract(old, domain.box)]
                survivors.extend((exits, replace(prior, box=part, full_cta=False)) for part in pieces)
            frontier.records = list(dict.fromkeys(survivors + body.records))
            frontier.first = list(dict.fromkeys(first))
            return
        if node.kind in ('guarded_group', 'participant_group'):
            alternatives = []
            optional = node.kind == 'guarded_group' and integer(node.condition) is None
            for _, child in node.children:
                branch = frontier.fork()
                visit(child, role, branch, conditional or optional)
                alternatives.append(branch)
            if optional and not any(label == 'else' for label,_ in node.children):
                alternatives.append(frontier.fork())
            if alternatives:
                frontier.join(alternatives)
            return
        for _, child in node.children:
            visit(child, role, frontier, conditional)

    # No launch edges are invented between separate WS roles. Common scope
    # operations keep their own stream until protocol interpretation binds them.
    roles = tuple(r.role_ref for r in scope.roles) + (None,)
    for role in roles:
        visit(scope.root, role, IssueFrontier(edges))
    return tuple(findings)
