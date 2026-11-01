"""Structural role coupling; no barrier counts, generations or dependency solve."""
from .contracts import BarrierReference, RoleAssociation, RoleComponent
from ..value_binding import operation_identity


BARRIER_ACTIONS = {
    'tl.mbarrier_wait_parity': 'wait',
    'tl.mbarrier_arrive': 'arrive',
    'tirx.ptx_arrive_barrier': 'arrive',
    'tirx.ptx_arrive_barrier_expect_tx': 'arrive_expect_tx',
    'tl.mbarrier_expect_tx': 'expect_tx',
    'tl.ptx_cp_async_barrier_noinc': 'async_arrive',
    'tirx.ptx_cp_async_barrier_noinc': 'async_arrive',
}
ADDRESSED_BARRIERS = frozenset(BARRIER_ACTIONS)


def _element_bounds(handle, node):
    """Bound a physical element offset over this endpoint's own coordinates.

    Bounds are independent between roles. Never subtract their symbolic indices
    to infer same-round equality/disjointness. Unknowns retain a candidate link.
    """
    from tilelang import tvm
    t = tvm.tirx
    buffer = handle.buffer
    strides = tuple(buffer.strides)
    if not strides:
        values, stride = [], t.IntImm('int32', 1)
        for extent in reversed(buffer.shape):
            values.append(stride)
            stride = stride * extent
        strides = tuple(reversed(values))
    expr = buffer.elem_offset + sum(i * s for i, s in zip(handle.indices, strides))
    analyzer = tvm.arith.Analyzer()
    for axis in node.context.axes:
        lo, size = axis.minimum.value, axis.extent.value
        if lo is not None and size is not None:
            analyzer.bind(axis.variable, tvm.ir.Range.from_min_extent(lo, size))
    bounds = analyzer.const_int_bound(expr)
    # TVM represents infinities by signed 64-bit extrema.
    if bounds.min_value <= -(1 << 63) + 1 or bounds.max_value >= (1 << 63) - 1:
        return None
    return int(bounds.min_value), int(bounds.max_value)


def collect_barriers(sites, by_ref):
    from tilelang import tvm
    t = tvm.tirx
    storage, result = {}, []
    for op in sites:
        if op.name not in BARRIER_ACTIONS or not isinstance(op.expression, t.Call) or not op.expression.args:
            continue
        handle = op.expression.args[0]
        if not isinstance(handle, t.BufferLoad):
            continue
        node = by_ref[op.occurrence]
        ref = storage.setdefault(handle.buffer.data, 'ws-barrier-storage:' + str(len(storage)))
        loops = tuple(n.occurrence for n in by_ref.values() if n.loop is not None
                      and op.occurrence[:len(n.occurrence)] == n.occurrence)
        result.append(BarrierReference(operation_identity(op), op.occurrence, ref, tuple(handle.indices),
            op.name, BARRIER_ACTIONS[op.name], tuple(op.expression.args), loops, _element_bounds(handle, node)))
    return tuple(result)


def complementary(left, right):
    """Return (contribution, wait, slot basis), or no structural association."""
    if left.storage_ref != right.storage_ref:
        return None
    if left.action == 'wait' and right.action in ('arrive', 'arrive_expect_tx', 'async_arrive'):
        left, right = right, left
    if left.action not in ('arrive', 'arrive_expect_tx', 'async_arrive') or right.action != 'wait':
        return None
    a, b = left.element_bounds, right.element_bounds
    if a is not None and b is not None:
        if a[1] < b[0] or b[1] < a[0]:
            return None
        if a[0] == a[1] == b[0] == b[1]:
            return left, right, 'same_constant_element'
    return left, right, 'possible_element_overlap'


def connected_components(vertices, edges):
    """Deterministic components, including isolated declared/compiler roles."""
    adjacent = {v: set() for v in vertices}
    for a, b in edges:
        adjacent[a].add(b)
        adjacent[b].add(a)
    result, seen = [], set()
    for vertex in adjacent:
        if vertex in seen:
            continue
        pending, members = [vertex], set()
        while pending:
            current = pending.pop()
            if current in seen:
                continue
            seen.add(current)
            members.add(current)
            pending.extend(adjacent[current] - seen)
        result.append(tuple(v for v in adjacent if v in members))
    return tuple(result)


def scope_associations(scope_id, roles, barriers, disjoint):
    owners = {op: r.role_id for r in roles for op in r.operation_refs}
    domains = {r.role_id: (r.participants.frame, r.participants.box.bounds) for r in roles}
    associations = []
    for i, left in enumerate(barriers):
        a = owners.get(left.operation_ref)
        if a is None:
            continue
        for right in barriers[i + 1:]:
            b = owners.get(right.operation_ref)
            if b is None or a == b or not disjoint(domains[a], domains[b]):
                continue
            match = complementary(left, right)
            if match is not None:
                contribution, wait, basis = match
                associations.append(RoleAssociation(owners[contribution.operation_ref], owners[wait.operation_ref],
                    contribution.operation_ref, wait.operation_ref, contribution.storage_ref, basis))
    parts = connected_components(tuple(r.role_id for r in roles),
                                 ((a.contributor_role, a.waiter_role) for a in associations))
    components = tuple(RoleComponent(scope_id + ':component:' + str(i), members,
        tuple(j for j, a in enumerate(associations) if a.contributor_role in members and a.waiter_role in members))
        for i, members in enumerate(parts))
    return tuple(associations), components
