"""Optional bank-service demand from a proved compiler read schedule.

Semantic bytes stay unchanged. Only finite, injective, scalar parallel reads
with complete active warps and a uniform service ratio are currently admitted.
No Buffer names, source text matching, runtime counters or case IDs are used.
"""
from collections import defaultdict
from itertools import product
from math import prod

POLICY = 'shared_scalar_read_32bank_service/v1'


def warp_service_bytes(addresses, element_bytes):
    """32 four-byte banks; reads of the same word broadcast in one wave."""
    banks = [set() for _ in range(32)]
    for address in addresses:
        for word in range(address // 4, (address + element_bytes - 1) // 4 + 1):
            banks[word % 32].add(word)
    return 128 * max(map(len, banks), default=0)


def uniform_ratio(points, width):
    """points = (physical thread, local instruction index, byte address)."""
    groups, per_thread = defaultdict(dict), defaultdict(dict)
    for thread, slot, address in points:
        if thread % 32 in groups[thread // 32, slot] or slot in per_thread[thread]:
            return None
        groups[thread // 32, slot][thread % 32] = address
        per_thread[thread][slot] = address
    # Adjacent scalar elements may become one vector instruction later. That
    # lowering needs its own evidence; do not count it as separate scalar loads.
    for slots in per_thread.values():
        for slot, address in slots.items():
            if slot + 1 in slots and abs(slots[slot + 1] - address) == width:
                return None
    ratios = set()
    for lanes in groups.values():
        if set(lanes) != set(range(32)):
            return None
        service = warp_service_bytes(lanes.values(), width)
        # This policy closes bank conflicts only; retain the existing model for
        # nonconflicting reads instead of changing all subword transactions.
        if service <= 128:
            return None
        ratios.add(service / (32 * width))
    return next(iter(ratios)) if len(ratios) == 1 else None


def _integer(expr, bindings, analyzer, t):
    value = analyzer.simplify(t.stmt_functor.substitute(expr, bindings))
    if not isinstance(value, t.IntImm):
        raise ValueError('nonconstant_read_layout')
    return int(value)


def read_ratio(module, op, profile, *, budget=65536):
    from tilelang import tvm
    t, a = tvm.tirx, tvm.arith.Analyzer()
    if (op.semantics['opcode'] != 'buffer_load' or profile['quantity']['metric'] != 'read_bytes'
            or profile['unresolved_fields'] or profile.get('grid_average')):
        return None
    expr = module.expressions[module.source_operations[op.source_id]['expr_ref']].raw
    if not isinstance(expr, t.BufferLoad) or not expr.buffer.scope().startswith('shared'):
        return None
    facts = [f for f in module.shared_read_layouts if f.buffer.same_as(expr.buffer)]
    if len(facts) != 1:
        return None
    fact = facts[0]
    dtype = tvm.DataType(expr.dtype)
    if dtype.lanes != 1 or dtype.bits not in (16, 32):
        return None
    width = dtype.bits // 8
    # Only independent output tiles for now. A changed temporal model must not
    # silently reuse a layout proof over an earlier execution domain.
    if any(d['kind'] != 'logical_element' for d in profile['domains']):
        return None
    try:
        from .integrate import Integrator
        activation = Integrator({}).substitute(profile['activation_expr'], {})
        axes = [(v, _integer(lo, {}, a, t), _integer(n, {}, a, t)) for v, lo, n in fact.axes]
        if prod(n for _, _, n in axes) > budget:
            return None
        lane, slot = fact.thread, fact.slot
        storage_indices, shape = fact.physical_indices, fact.physical_shape
        if len(storage_indices) != len(shape) or expr.buffer.strides:
            return None
        offset = t.IntImm('int64', 0)
        for i, n in zip(storage_indices, shape):
            offset = offset * n + i
        offset += expr.buffer.elem_offset
        compiled = {}
        for coords in product(*(range(lo, lo + n) for _, lo, n in axes)):
            binds = {v: t.const(x, v.dtype) for (v, _, _), x in zip(axes, coords)}
            index = tuple(_integer(i, binds, a, t) for i in fact.indices)
            if index in compiled:
                return None
            compiled[index] = (_integer(lane, binds, a, t),
                _integer(slot, binds, a, t), width * _integer(offset, binds, a, t))
        domains = [(module.symbol_objects[d['axis_id']], _integer(d['lower'], {}, a, t),
                    _integer(d['extent'], {}, a, t)) for d in profile['domains']]
        if prod(n for _, _, n in domains) > budget or any(d.get('step', 1) != 1 for d in profile['domains']):
            return None
        selected, seen = [], set()
        for coords in product(*(range(lo, lo + n) for _, lo, n in domains)):
            binds = {v: t.const(x, v.dtype) for (v, _, _), x in zip(domains, coords)}
            if not _integer(activation, binds, a, t):
                continue
            index = tuple(_integer(i, binds, a, t) for i in expr.indices)
            if index in seen or index not in compiled:
                return None
            seen.add(index)
            selected.append(compiled[index])
        participants = op.participants.value.get('exact_points')
        if (participants is None or tuple(module.device.threads[1:]) != (1, 1) or
                any(any(point[1:]) for point in participants)):
            return None
        threads = {point[0] for point in participants}
        if any(p[0] not in threads for p in selected):
            return None
        return uniform_ratio(selected, width)
    except (ValueError, TypeError, AttributeError, tvm.error.TVMError):
        return None


def apply(builder, op, profile):
    ratio = read_ratio(builder.m, op, profile, budget=builder.budget)
    if ratio is not None and ratio > 1:
        profile['quantity']['shared_read_service_ratio'] = ratio
        profile['quantity']['work_cost_assumptions'] = tuple(
            profile['quantity'].get('work_cost_assumptions', ())) + (POLICY,)
        profile['assumptions'].append(POLICY)


def discard_changed_model(profile):
    if 'shared_read_service_ratio' not in profile['quantity']:
        return profile
    updated = dict(profile, quantity=dict(profile['quantity']))
    updated['quantity'].pop('shared_read_service_ratio')
    updated['quantity']['work_cost_assumptions'] = tuple(
        v for v in profile['quantity'].get('work_cost_assumptions', ()) if v != POLICY
    ) + ('shared_read_layout_proof_invalidated_by_model_projection',)
    return updated
