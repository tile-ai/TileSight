"""Recognize WS from captured structure; no barrier matching or re-parsing TIR.

An explicit compiler marker is authoritative. Unmarked scopes require recurrent
disjoint thread domains mentioning the same addressed mbarrier storage. This is
role-group recognition, not proof of handoff between specific barrier elements.
"""
from dataclasses import replace

from ..structure import WS_SCOPE_ATTRIBUTE
from ..value_binding import operation_identity
from .contracts import WSNode, WSRole, BarrierReference

# Only operand zero denotes a barrier handle in these registered calls.
ADDRESSED_BARRIERS = frozenset((
    'tl.mbarrier_wait_parity', 'tirx.ptx_arrive_barrier',
    'tirx.ptx_arrive_barrier_expect_tx', 'tl.mbarrier_expect_tx',
))


def _walk(node):
    yield node
    for _, child in node.children:
        yield from _walk(child)


def _within(path, parent):
    return path[:len(parent)] == parent


def _key(domain):
    if domain is None or not domain.definite or not domain.reliable or domain.empty or domain.box is None:
        return None
    return domain.frame, domain.box.bounds


def _disjoint(left, right):
    return left[0] == right[0] and any(b <= c or d <= a for (a, b), (c, d) in zip(left[1], right[1]))


def declared_domain(node):
    return (node.declaration_participants if node.context.empty and node.declaration_participants is not None
            else node.context.participants)


def _contains(outer, inner):
    return outer[0] == inner[0] and all(a <= c and d <= b for (a, b), (c, d) in zip(outer[1], inner[1]))


def _lca(left, right):
    length = 0
    while length < min(len(left), len(right)) and left[length] == right[length]:
        length += 1
    return left[:length]


def annotate_ws(root, operation_sites, issuers, *, declared_scopes=None):
    """Attach typed WS payloads without changing source identity or tree order."""
    from tilelang import tvm
    t = tvm.tirx
    nodes = tuple(_walk(root))
    by_ref = {n.occurrence: n for n in nodes}
    sites = tuple(operation_sites)
    issuer_map = {b.occurrence: b.issuer_ref for b in issuers.bindings}
    storage, barriers = {}, []
    for op in sites:
        if op.name not in ADDRESSED_BARRIERS or not isinstance(op.expression, t.Call) or not op.expression.args:
            continue
        handle = op.expression.args[0]
        if not isinstance(handle, t.BufferLoad):
            continue
        ref = storage.setdefault(handle.buffer.data, 'ws-barrier-storage:' + str(len(storage)))
        barriers.append(BarrierReference(operation_identity(op), op.occurrence, ref, tuple(handle.indices)))

    markers = {n.occurrence for n in nodes if n.syntax is not None
               and n.syntax.kind == 'attribute' and n.syntax.attribute('attr_key') == WS_SCOPE_ATTRIBUTE}
    scopes = ({p: ('compiler_marker', set()) for p in markers} if declared_scopes is None else
              {p: (basis, set(domains)) for p, basis, domains in declared_scopes})
    recurrent = []
    for node in nodes if declared_scopes is None else ():
        if node.loop is None or node.loop.execution != 'temporal' or node.context.empty:
            continue
        domain = _key(node.context.participants)
        if domain is None or node.context.participants.full_cta:
            continue
        # The highest same-domain ancestor retains the entire role fragment,
        # including startup and drain. Do not lift through enclosing epochs.
        fragment = node.occurrence
        while fragment and _key(by_ref[fragment[:-1]].context.participants) == domain:
            fragment = by_ref[fragment[:-1]].occurrence
        epoch = tuple(n.occurrence for n in nodes if n.loop is not None and n.loop.execution == 'temporal'
                      and n.occurrence != fragment and _within(fragment, n.occurrence))
        handles = frozenset(b.storage_ref for b in barriers if _within(b.occurrence, node.occurrence))
        if handles:
            enclosing = tuple(p for p in markers if _within(node.occurrence, p))
            marker = max(enclosing, key=len) if enclosing else None
            recurrent.append((domain, fragment, epoch, handles, marker))

    # Shared storage connects roles, never supplies dependency direction.
    for i, (left, lf, le, lh, lm) in enumerate(recurrent):
        for right, rf, re, rh, rm in recurrent[i + 1:]:
            if le != re or lm != rm or not _disjoint(left, right) or not lh.intersection(rh):
                continue
            scope = _lca(lf, rf)
            marked = [p for p in markers if _within(scope, p)]
            if marked:
                scope = max(marked, key=len)
            basis, domains = scopes.setdefault(scope, ('recurrent_disjoint_domains_shared_mbarrier_storage', set()))
            domains.update((left, right))

    payloads = {}
    for path, (basis, domains) in sorted(scopes.items()):
        members = tuple(n for n in nodes if _within(n.occurrence, path)
                        and not any(p != path and _within(p, path) and _within(n.occurrence, p) for p in scopes))
        member_refs = {n.occurrence for n in members}
        if declared_scopes is not None and basis != 'compiler_marker':
            domains.update(k for n in members if n.loop is not None and n.loop.execution == 'temporal'
                           and declared_domain(n) is not None and not declared_domain(n).full_cta
                           and (k := _key(declared_domain(n))) is not None)
        if basis == 'compiler_marker':
            # Marker roles come from outermost participant arms, not nested
            # thread subsets; incomplete domains remain local diagnostics.
            for node in members:
                if node.domain_fact is not None and node.domain_fact.classification == 'participant_partition':
                    if any(p.domain_fact is not None and p.domain_fact.classification == 'participant_partition'
                           and p.occurrence != node.occurrence and _within(node.occurrence, p.occurrence) for p in members):
                        continue
                    domains.update(k for _, child in node.children if (child.syntax is not None or child.children)
                                   and (k := _key(declared_domain(child))) is not None)
        # A proper subdomain is a fragment of its enclosing physical role,
        # not an independent owner. Actual operation participation stays intact.
        domains = {d for d in domains if not any(d != parent and _contains(parent, d) for parent in domains)}
        scope_id = 'ws:' + ('.'.join(map(str, path)) or 'root')
        local_sites = tuple(s for s in sites if s.occurrence in member_refs)
        roles, owned, issues = [], set(), []
        for domain in sorted(domains):
            matches = []
            for n in members:
                actual = _key(declared_domain(n))
                owners = [d for d in domains if actual is not None and _contains(d, actual)]
                if owners == [domain] and (n.syntax is not None or n.children):
                    matches.append(n)
            if not matches:
                continue
            fragments = tuple(n.occurrence for n in matches if not any(
                p.occurrence != n.occurrence and _within(n.occurrence, p.occurrence) for p in matches))
            role_sites = []
            for op in local_sites:
                # Role membership follows the preserved fragment tree even if
                # a nested guard has uncertain participation. Do not reclassify
                # guarded role operations as common CTA work.
                if any(_within(op.occurrence, f) for f in fragments):
                    role_sites.append(op)
            refs = tuple(operation_identity(s) for s in role_sites)
            if owned.intersection(refs):
                raise ValueError('WS operation occurrence has multiple structural owners')
            owned.update(refs)
            role_members = tuple(n for n in members if any(_within(n.occurrence, f) for f in fragments))
            role_domain = next(declared_domain(n) for n in members if _key(declared_domain(n)) == domain)
            roles.append(WSRole(scope_id + ':role:' + str(len(roles)), role_domain,
                fragments, tuple(n.occurrence for n in role_members if n.loop is not None and n.loop.execution == 'temporal'),
                refs, tuple(dict.fromkeys(issuer_map[s.occurrence] for s in role_sites if issuer_map.get(s.occurrence))),
                'inactive' if all(by_ref[p].context.empty for p in fragments) else 'active'))
        if not roles:
            issues.append('ws_role_domains_unresolved')
        for op in local_sites:
            if operation_identity(op) not in owned:
                actual = _key(declared_domain(by_ref[op.occurrence]))
                if actual is not None and sum(_contains(d, actual) for d in domains) > 1:
                    issues.append('ws_role_ownership_ambiguous:' + operation_identity(op))
        for n in members:
            if n.domain_fact is not None and n.domain_fact.classification == 'participant_partition':
                if any(_key(declared_domain(c)) is None and not c.context.empty for _, c in n.children):
                    issues.append('ws_participant_domain_unresolved:' + '.'.join(map(str, n.occurrence)))
        from ..operations import _SYNC_CALLS
        payloads[path] = WSNode(scope_id, path, basis, tuple(roles),
            tuple(operation_identity(s) for s in local_sites if operation_identity(s) not in owned),
            tuple(n.occurrence for n in members if n.kind == 'declaration'),
            tuple(operation_identity(s) for s in local_sites if s.name in _SYNC_CALLS or s.name in ADDRESSED_BARRIERS),
            tuple(b for b in barriers if b.occurrence in member_refs), tuple(dict.fromkeys(issues)))

    def attach(node):
        return replace(node, children=tuple((r, attach(c)) for r, c in node.children), ws=payloads.get(node.occurrence))
    return attach(root)
