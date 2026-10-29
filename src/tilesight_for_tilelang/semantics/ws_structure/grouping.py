"""Group recurrent roles before choosing structural anchors."""
from .associations import complementary, connected_components


def discover_scopes(recurrent, markers, disjoint, lca):
    roles = {}
    for domain, fragment, epoch, barriers, marker in recurrent:
        role = roles.setdefault((domain, epoch, marker), {'fragments': set(), 'barriers': {}})
        role['fragments'].add(fragment)
        role['barriers'].update((b.operation_ref, b) for b in barriers)
    vertices = tuple(roles)
    edges = []
    for i, left in enumerate(vertices):
        for right in vertices[i + 1:]:
            if left[1:] != right[1:] or not disjoint(left[0], right[0]):
                continue
            if any(complementary(a, b) is not None
                   for a in roles[left]['barriers'].values() for b in roles[right]['barriers'].values()):
                edges.append((left, right))
    scopes = {p: ('compiler_marker', set()) for p in markers}
    for component in connected_components(vertices, edges):
        if len(component) < 2:
            continue
        fragments = sorted({p for v in component for p in roles[v]['fragments']})
        anchor = fragments[0]
        for fragment in fragments[1:]:
            anchor = lca(anchor, fragment)
        marker = component[0][2]
        if marker is not None:
            anchor = marker
        _, domains = scopes.setdefault(anchor, ('recurrent_roles_synchronization_component', set()))
        domains.update(v[0] for v in component)
    return scopes
