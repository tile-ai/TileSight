"""Participant capability obligations on the public staged path.

Expected sets are specified independently of either parser. No legacy visitor
is used as an oracle. These are permanent semantic tests, not scan-count guards.
"""
from itertools import product

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, analyze_pipeline_scopes)
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import participant_domain
from tilesight_for_tilelang.semantics.context import ExpressionContext

pytestmark = needs_tilelang


def fixture(case):
    from tilelang import tvm
    t = tvm.tirx
    tx, ty, k, warp = (t.Var(n, 'int32') for n in ('tx', 'ty', 'k', 'warp'))
    flag = t.decl_buffer((1,), 'int32', name='flag')
    out = t.decl_buffer((1,), 'int32', scope='local', name='out')
    predicates = {
        'interval': tx < 32, 'quotient': tx // 32 == 0,
        'alias': warp == 0, 'cast': t.Cast('int64', tx) // 32 == 0,
        'nested': tx // 32 == 0, 'modulo': tx % 32 == 0,
        'stride_intersection': tx % 64 == 0,
        'affine': tx * 2 < 64, 'union': t.Or(tx < 16, tx >= 240),
        'supplied': tx < flag[0], 'runtime': tx < flag[0],
        'loop': tx < 256 - t.shift_left(1, k),
        'multi_axis': tx + 32 * ty < 48,
        'modulo_then': tx % 32 == 0, 'inactive': tx < 0,
        'unsafe_cast': t.Cast('uint8', tx + 1) < t.IntImm('uint8', 32),
    }
    store = lambda value: t.BufferStore(out, t.IntImm('int32', value), [0])
    body = t.IfThenElse(predicates[case], store(1), None if case == 'modulo_then' else store(2))
    if case == 'alias':
        body = t.SeqStmt([t.Bind(warp, tx // 32), body])
    if case == 'nested':
        body = t.IfThenElse(tx < 64, body, store(3))
    if case == 'stride_intersection':
        body = t.IfThenElse(t.And(tx >= 64, tx < 128),
            t.IfThenElse(tx % 32 == 0, body, None), None)
    body = t.For(k, 0, 8, t.ForKind.SERIAL, body,
                 annotations={'tl_pipelined_num_stages': 2})
    if case == 'multi_axis':
        iy = t.IterVar(tvm.ir.Range(0, 4), ty, t.IterVar.ThreadIndex, 'threadIdx.y')
        body = t.AttrStmt(iy, 'thread_extent', 4, body)
    ix = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    body = t.AttrStmt(ix, 'thread_extent', 256, body)
    context = ExpressionContext({})
    if case == 'supplied':
        context.contents[flag.data] = ((1,), ('fill', 32))
        context.content_views[flag.data] = flag
    structure = analyze_structure(body, context=context)
    selected = select_branches(structure)
    p1 = normalize_execution_structure(selected)
    return structure, selected, p1


def domains(stage, results):
    structure, selected, p1 = results
    if stage in ('structure', 'selection'):
        root = structure.normalized_root if stage == 'structure' else selected.normalized_root
        return [(int(n.syntax.statement.value), participant_domain(n))
                for n in walk_structure(root) if n.syntax is not None
                and n.syntax.kind == 'store' and not n.context.empty]
    if stage == 'p1':
        return [(int(o.site.expression), participant_domain(o.context))
                for o in p1.operations if o.site.kind == 'store' and o.disposition == 'retained']
    p2 = analyze_pipeline_scopes(p1)
    return [(int(o.endpoint.operation.site.expression), o.domain)
            for plan in p2.plans for o in plan.same_round.projection.operations
            if o.endpoint.operation.site.kind == 'store' and o.active]


def expected(case):
    full = set(range(256))
    if case == 'multi_axis':
        all_points = set(product(range(256), range(4)))
        yes = {(x, y) for x, y in all_points if x + 32*y < 48}
        return {1: yes, 2: all_points - yes}
    if case == 'nested':
        sets = {1: set(range(32)), 2: set(range(32, 64)), 3: set(range(64, 256))}
    elif case == 'stride_intersection':
        sets = {1: {64}, 2: {96}}
    elif case == 'modulo_then':
        sets = {1: set(range(0, 256, 32))}
    elif case == 'inactive':
        sets = {2: full}
    else:
        yes = (set(range(0, 256, 32)) if case == 'modulo' else
               set(range(16)) | set(range(240, 256)) if case == 'union' else set(range(32)))
        sets = {1: yes, 2: full - yes}
    return {value: {(x,) for x in points} for value, points in sets.items()}


@pytest.mark.parametrize('stage', ['structure', 'selection', 'p1', 'p2'])
@pytest.mark.parametrize('case', ['interval', 'quotient', 'alias', 'cast', 'nested',
    'modulo', 'modulo_then', 'stride_intersection', 'affine', 'union', 'supplied', 'multi_axis', 'inactive'])
def test_exact_membership_survives_each_stage(case, stage):
    actual = {}
    for value, domain in domains(stage, fixture(case)):
        assert domain.definite and domain.box is not None, (case, stage, value, domain)
        points = set(product(*(range(a, b) for a, b in domain.box.bounds)))
        assert not (actual.setdefault(value, set()) & points), 'duplicate participant instance'
        actual[value].update(points)
    assert actual == expected(case)


@pytest.mark.parametrize('case', ['runtime', 'loop', 'unsafe_cast'])
def test_unresolved_membership_is_not_claimed_exact(case):
    results = fixture(case)
    for stage in ('structure', 'selection', 'p1', 'p2'):
        rows = domains(stage, results)
        assert rows and all(not d.definite for _, d in rows)
        assert all(d.box is not None and d.box.bounds == ((0, 256),) for _, d in rows)


def test_loop_value_predicate_does_not_narrow_physical_membership():
    from tilelang import tvm
    t = tvm.tirx
    tx, k = (t.Var(n, 'int32') for n in ('tx', 'k'))
    out = t.decl_buffer((1,), 'int32', scope='local', name='out')
    body = t.IfThenElse(k < 4, t.BufferStore(out, 1, [0]), None)
    body = t.For(k, 0, 8, t.ForKind.SERIAL, body,
                 annotations={'tl_pipelined_num_stages': 2})
    ix = t.IterVar(tvm.ir.Range(0, 256), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    selected = select_branches(analyze_structure(t.AttrStmt(ix, 'thread_extent', 256, body)))
    stores = [n for n in walk_structure(selected.normalized_root)
              if n.syntax is not None and n.syntax.kind == 'store']
    assert stores
    assert all(participant_domain(n).all_threads for n in stores)


@pytest.mark.parametrize('case', ['modulo', 'stride_intersection', 'union', 'multi_axis'])
def test_partitioned_work_remains_per_invocation(case):
    from tilesight_for_tilelang.semantics.workload import extract_operation_work
    from math import prod
    _, selected, _ = fixture(case)
    work = extract_operation_work(selected)
    contexts = {n.occurrence: n for n in walk_structure(selected.normalized_root)}
    totals = {}
    for op in work.operations:
        if op.name != 'store':
            continue
        node = contexts[op.occurrence]
        domain = participant_domain(node)
        assert domain.definite
        quantity, = op.quantities
        assert quantity.metric == 'write_bytes' and quantity.basis == 'scalar_invocation'
        assert int(quantity.formula) == 4
        value = int(node.syntax.statement.value)
        totals[value] = totals.get(value, 0) + 4 * prod(b-a for a,b in domain.box.bounds)
    assert totals == {value: 4*len(points) for value,points in expected(case).items()}
