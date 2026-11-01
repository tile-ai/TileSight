"""Forward physical-thread issue and expression order over P1's prepared tree.

No memory relation or asynchronous completion is inferred in this stage.
"""
from dataclasses import replace
from collections import defaultdict
from ..pipeline_participants import IssueFrontier
from ...dependency_pass.geometry import subtract
from ...participant_domains import integer


def analyze_role_issue(scope, endpoints, edges, closures=None):
    items = defaultdict(list)
    for e in endpoints:
        items[e.endpoint_ref].append(e)
    loops = {l.loop_ref: l for l in scope.loops}
    findings = []

    def statement_cell(node, frontier, own, conditional=False):
        if not own:
            return
        # Build direct expression links from the complete source inventory.
        # Filtering to active projected events first could bypass a pending call
        # and incorrectly connect its argument directly to an outer expression.
        sources = {identity: items[identity][0].source for identity in node.operations}
        paths = {e.operation.site.expression_path: identity for identity,e in sources.items()}
        parents, children = {}, {identity: set() for identity in sources}
        for path, identity in paths.items():
            candidates = [p for p in paths if len(p) < len(path) and path[:len(p)] == p]
            parent = paths[max(candidates, key=len)] if candidates else (
                paths.get(('store',)) if path == ('value',) else None)
            if parent is not None:
                parents[identity] = parent
                if sources[identity].disposition != 'inactive':
                    children[parent].add(identity)
        projected = {e.endpoint_ref:e for e in own}
        for identity,event in projected.items():
            parent = parents.get(identity)
            if parent in projected:
                edges.add(event.event_id, projected[parent].event_id, kind='expression_value',
                          evidence='direct source operand path in the same thread cell')
            elif parent is not None and sources[parent].disposition != 'inactive':
                findings.append((event.event_id, 'expression_parent_event_pending'))
            if any(child not in projected for child in children[identity]):
                findings.append((event.event_id, 'expression_operand_event_pending'))
        entries = tuple(e.event_id for e in own if not children[e.endpoint_ref])
        exits = tuple(e.event_id for e in own if e.endpoint_ref not in parents)
        domain = own[0].participants
        if domain is None:
            findings.append((node.node_id, 'issue_participant_domain_unavailable'))
            return
        # All subexpressions belong to this statement's captured participation.
        # Operand guards do not make every sibling execute unconditionally.
        conditional |= any(e.operation.operand_guards for e in own)
        if conditional:
            domain = replace(domain, definite=False, full_cta=False)
        frontier.statement(entries, exits, domain)

    def statement(node, frontier, conditional=False):
        cells = defaultdict(list)
        for identity in node.operations:
            for event in items[identity]:
                if event.disposition == 'active':
                    cells[(event.participants.frame, event.participants.box)].append(event)
        # Independent thread cells have independent event identities. None of
        # their expression or issue edges reconnects through the source endpoint.
        # These disjoint updates commute. Alternative-branch joining here would
        # resurrect old records retained by another cell's unchanged projection.
        for own in cells.values():
            statement_cell(node, frontier, own, conditional)

    def visit(node, frontier, conditional=False):
        if node.activation == 'inactive':
            return
        if node.kind == 'unresolved_loop':
            findings.append((node.node_id, 'issue_order_inside_unresolved_loop_pending'))
            return
        statement(node, frontier, conditional)
        if node.kind == 'role_loop':
            count = integer(loops[node.loop_ref].effective_extent)
            if count == 0:
                return
            # Loop bodies need their own frontier. Crossing the boundary only
            # records finite first/last issue relations, never completion.
            body = IssueFrontier(edges)
            for _, child in node.children:
                visit(child, body, conditional)
            if not body.first:
                return
            if closures is not None:
                for exits, prior in body.records:
                    for entries, following in body.first:
                        if prior.frame != following.frame or prior.box is None or following.box is None:
                            continue
                        if all(max(a,c)<min(b,d) for (a,b),(c,d) in zip(prior.box.bounds,following.box.bounds)):
                            closures.extend((s,t,node.loop_ref) for s in exits for t in entries)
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
                visit(child, branch, conditional or optional)
                alternatives.append(branch)
            if optional and not any(label == 'else' for label,_ in node.children):
                alternatives.append(frontier.fork())
            if alternatives:
                frontier.join(alternatives)
            return
        for _, child in node.children:
            visit(child, frontier, conditional)

    # Role ownership is not a physical-thread partition: a common operation can
    # overlap several roles. One traversal retains its single endpoint and lets
    # the frontier connect only overlapping (or explicitly uncertain) domains.
    # Alternative branches still fork; disjoint groups acquire no order edges.
    visit(scope.root, IssueFrontier(edges))
    return tuple(findings)
