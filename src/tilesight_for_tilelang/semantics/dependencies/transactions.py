"""Original TMA transaction amounts; no generation or completion inference."""
from dataclasses import replace

from ..contracts import (TransactionAmount, CopyTransaction,
                         ExplicitTransactionExpectation, TransactionFacts)
from .domains import resolve, domain_gaps
from .participants import _bounds
from .participation import measure_domain
from .regions import _same, _true
from .sequence import _gap
from .sync_arithmetic import contribution


class _Unknown(Exception):
    pass


def _tir():
    from tilelang import tvm
    return tvm, tvm.tirx


def _checked(expr, domain):
    value, reason = resolve(expr, domain)
    if reason:
        raise _Unknown(reason)
    _, t = _tir()
    return t.IntImm('int64', value) if type(value) is int else value


def _region(original, domain):
    """Pure leaf decoder; validate original evaluation before simplification."""
    _, t = _tir()
    if (not isinstance(original, t.Call) or
            str(getattr(original.op, 'name', '')) not in ('tl.region', 'tl.tileop.region') or
            len(original.args) < 3 or not isinstance(original.args[0], t.BufferLoad)):
        raise _Unknown('transaction_region_form_not_interpreted')
    load, mode, *extents = original.args
    buffer = load.buffer
    if len(extents) != len(load.indices) or len(extents) != len(buffer.shape):
        raise _Unknown('transaction_region_rank_not_interpreted')
    ctx = domain.expression_context
    for expr in (*load.indices, buffer.elem_offset, *buffer.strides):
        _checked(expr, domain)
    mask = _checked(mode, domain)
    predicate = getattr(load, 'predicate', None)
    if predicate is not None and not _true(_checked(predicate, domain), ctx):
        raise _Unknown('transaction_region_predicate_not_interpreted')
    sizes = tuple(_checked(e, domain) for e in extents)
    if any(not _true(e >= 0, ctx) for e in sizes):
        raise _Unknown('transaction_region_extent_not_interpreted')
    elements = t.IntImm('int64', 1)
    for size in sizes:
        elements = _checked(elements * t.Cast('int64', size), domain)
    return buffer, elements, mask


def payload_bytes(elements, dtype_name, domain):
    """Pinned TileLang payload conversion, independent of allocation span."""
    tvm, t = _tir()
    if dtype_name == 'float4_e2m1_unpacked':
        bits = 4
    else:
        dtype = tvm.DataType(dtype_name)
        if dtype.lanes != 1:
            raise _Unknown('transaction_payload_dtype_not_interpreted')
        bits = dtype.bits
    if bits <= 0:
        raise _Unknown('transaction_payload_dtype_not_interpreted')
    size = _checked(elements * t.IntImm('int64', bits), domain)
    return _checked(t.floordiv(size + t.IntImm('int64', 7), 8), domain)


def _payload(effect):
    _, t = _tir()
    if len(effect.operands) != 2:
        raise _Unknown('transaction_copy_operands_not_interpreted')
    src, _, read = _region(effect.operands[0], effect.domain)
    dst, elements, write = _region(effect.operands[1], effect.domain)
    ctx = effect.domain.expression_context
    if (src.scope() != 'global' or dst.scope() not in ('shared', 'shared.dyn') or
            not _true(t.EQ(read, 1), ctx) or not _true(t.EQ(write, 2), ctx)):
        raise _Unknown('transaction_copy_direction_not_interpreted')
    # This contract describes regular tile TMA intent, not cluster/multicast.
    if any('cluster' in key or 'multicast' in key for key, _ in effect.annotations):
        raise _Unknown('transaction_cluster_payload_not_interpreted')
    return payload_bytes(elements, str(dst.dtype), effect.domain)


def _amount(effect, expression, count, reasons=()):
    """Use domain uniformity, never sample one issuer then multiply blindly."""
    _, t = _tir()
    gaps = list(reasons) + list(domain_gaps(effect.domain))
    if expression is None:
        return TransactionAmount(issuer_count=count, gaps=tuple(dict.fromkeys(gaps)))
    domain, ctx = effect.domain, effect.domain.expression_context
    uniform = expression
    physical = [a for a in domain.axes if a.execution == 'thread']
    substitutions = {}
    for axis in physical:
        bounds = _bounds(domain, axis)
        if bounds is None:
            gaps.append('transaction_issuer_domain_not_interpreted')
            continue
        substitutions[axis.variable] = t.IntImm(axis.variable.dtype, bounds[0])
    uniform = ctx.analyzer.simplify(t.stmt_functor.substitute(expression, substitutions))
    if not _true(t.EQ(expression, uniform), ctx):
        gaps.append('transaction_amount_not_uniform')
    variables = []
    t.stmt_functor.post_order_visit(expression,
        lambda n: variables.append(n) if isinstance(n, t.Var) else None)
    if any(not any(_same(v, a.variable) for a in domain.axes) for v in variables):
        gaps.append('transaction_amount_free_coordinate')
    if not _true(expression >= 0, ctx):
        gaps.append('transaction_amount_not_nonnegative')
    if not _true(t.Cast('int64', expression) <= t.IntImm('int64', 2**32-1), ctx):
        gaps.append('transaction_byte_operand_uint32_conversion_not_interpreted')
    aggregate = None
    if count is None:
        gaps.append('transaction_issuer_count_not_interpreted')
    if not gaps:
        try:
            aggregate = ctx.analyzer.simplify(_checked(
                t.Cast('int64', uniform) * t.IntImm('int64', count), domain))
        except _Unknown as error:
            gaps.append(str(error))
    return TransactionAmount(expression, uniform if not gaps else None,
                             count, aggregate, tuple(dict.fromkeys(gaps)))


def _implicit_amount(effect, inventory):
    issuer = contribution(effect, inventory)
    try:
        expression = _payload(effect)
        reasons = issuer.gaps
    except _Unknown as error:
        expression, reasons = None, issuer.gaps + (str(error),)
    return _amount(effect, expression, issuer.count, reasons)


def _explicit_amount(effect):
    measure = measure_domain(effect.domain)
    try:
        if len(effect.operands) != 2:
            raise _Unknown('transaction_expect_operands_not_interpreted')
        expression = _checked(effect.operands[1], effect.domain)
        reasons = measure.gaps
    except _Unknown as error:
        expression, reasons = None, measure.gaps + (str(error),)
    # Element/temporal axes remain source coordinates, not multiplicities here.
    return _amount(effect, expression, measure.physical_threads, reasons)


def _compatible(a, b):
    tvm, _ = _tir()
    return (a.identity == b.identity and tvm.ir.structural_equal(a.slot, b.slot) and
            a.owner_ids == b.owner_ids and a.contribution == b.contribution and
            tvm.ir.structural_equal(a.leader_scope, b.leader_scope) and
            tvm.ir.structural_equal(a.operands, b.operands) and
            tvm.ir.structural_equal(dict(a.annotations), dict(b.annotations)))


def interpret_transactions(inventory, participants):
    """Deduplicate original effect references, not distinct source copies."""
    copies, explicit, gaps = [], [], list(inventory.gaps)
    groups, seen = {}, set()
    for effect in inventory.effects:
        key = (effect.source, id(effect.domain), effect.effect_index)
        if key in seen:
            continue
        seen.add(key)
        if (effect.origin == 'tile_implicit' and effect.mechanism == 'tma_load' and
                effect.kind in ('expect_transaction', 'transaction_complete')):
            groups.setdefault((effect.source, id(effect.domain), effect.owner_ids), []).append(effect)
        elif effect.origin == 'explicit' and effect.kind == 'expect_transaction':
            amount = _explicit_amount(effect)
            explicit.append(ExplicitTransactionExpectation(effect, amount))
            gaps.extend(_gap(effect.source, r) for r in amount.gaps)
    for effects in groups.values():
        seed = effects[0]
        owners = [o for o in participants.owners if o.owner_id in seed.owner_ids
                  and o.source == seed.source and o.domain is seed.domain]
        reasons = []
        owner = owners[0] if len(owners) == 1 and len(seed.owner_ids) == 1 else None
        if owner is None:
            reasons.append('transaction_original_owner_not_identified')
        expected = [e for e in effects if e.kind == 'expect_transaction']
        completed = [e for e in effects if e.kind == 'transaction_complete']
        expect = expected[0] if len(expected) == 1 else None
        complete = completed[0] if len(completed) == 1 else None
        if expect is None or complete is None:
            reasons.append('transaction_implicit_endpoints_not_paired')
        elif not _compatible(expect, complete):
            reasons.append('transaction_implicit_endpoints_disagree')
        amount = _implicit_amount(seed, inventory)
        if reasons:
            amount = replace(amount, aggregate_bytes=None)
        if seed.identity is None or seed.slot is None:
            reasons.append('transaction_barrier_address_not_interpreted')
        copies.append(CopyTransaction(seed, owner, expect, complete, amount, tuple(reasons)))
        gaps.extend(_gap(seed.source, r) for r in (*reasons, *amount.gaps))
    return TransactionFacts(inventory, participants, tuple(copies), tuple(explicit), tuple(gaps))
