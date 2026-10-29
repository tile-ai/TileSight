"""Transport WS boundaries; rebuild ownership from current contextual facts."""
from dataclasses import replace
from .recognition import _walk, _within, _disjoint, _key, annotate_ws, declared_domain


def compatible_context(old, new):
    """Physical domains and enclosing temporal epochs constrain provenance."""
    a, b = declared_domain(old), declared_domain(new)
    if a is not None and b is not None and a.box is not None and b.box is not None:
        if a.frame != b.frame or _disjoint((a.frame, a.box.bounds), (b.frame, b.box.bounds)):
            return False
    epochs = lambda n: tuple(axis.source for axis in n.context.axes if axis.execution == 'temporal')
    return epochs(old) == epochs(new)


def rebind_ws(root, sites, issuers, origin):
    nodes = tuple(_walk(root))
    originals = tuple(n for n in _walk(origin.normalized_root) if n.ws is not None)
    old_nodes = {n.occurrence: n for n in _walk(origin.normalized_root)}
    anchors, provenance, findings, memberships = {}, {}, {}, {}
    for new in nodes:
        if new.syntax is None:
            continue
        candidates = tuple(old for old in originals if old.source == new.source and old.syntax is not None
                           and old.syntax.kind == new.syntax.kind and compatible_context(old, new))
        if not candidates:
            continue
        if any(n.occurrence != new.occurrence and _within(new.occurrence, n.occurrence)
               and n.source == new.source and n.syntax is not None and n.syntax.kind == new.syntax.kind for n in nodes):
            continue
        path = new.occurrence
        bases = {old.ws.recognition_basis for old in candidates}
        anchors[path] = next(iter(bases)) if len(bases) == 1 else 'retained_ws_boundary'
        provenance[path] = tuple(old.ws.scope_id for old in candidates)
        findings[path] = ('ws_occurrence_origin_ambiguous',) if len(candidates) > 1 else ()
        fragments = tuple(old_nodes[p] for old in candidates for role in old.ws.roles for p in role.fragment_refs)
        memberships[path] = {key for n in nodes if _within(n.occurrence, path)
            and any(n.source == old.source and compatible_context(old, n)
                    and (n.syntax.kind if n.syntax else None) == (old.syntax.kind if old.syntax else None)
                    for old in fragments)
            and (key := _key(declared_domain(n))) is not None}
    # Explicit boundaries disable discovery. The single ownership builder
    # refreshes every role, including partial and inactive declarations.
    refreshed = annotate_ws(root, sites, issuers,
        declared_scopes=tuple((p, basis, memberships[p]) for p, basis in anchors.items()))
    def attach(node):
        scope = node.ws
        if scope is not None:
            scope = replace(scope, issues=tuple(dict.fromkeys((*scope.issues, *findings[node.occurrence]))),
                            origin_scope_refs=provenance[node.occurrence])
        return replace(node, children=tuple((r, attach(c)) for r, c in node.children), ws=scope)
    return attach(refreshed)
