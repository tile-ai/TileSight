"""Temporal coordinate equations; not a general loop reaching-definition test."""

from collections import OrderedDict
from dataclasses import replace
from itertools import product

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.contracts import (
    AccessFact, Buf, ExecutionAxis, LoopN, Op, ParticipationDomain, Program,
    SourceBuffer, SourceRef)
from tilesight_for_tilelang.semantics.dependencies.recursive import enter_axis, restrict, root_domain
from tilesight_for_tilelang.semantics.dependencies.regions import normalize
from tilesight_for_tilelang.semantics.dependencies.temporal import match_translated

t = tvm.tirx


def axis(name='loop', start=2, extent=8, dtype='int64'):
    return ExecutionAxis(SourceRef((name,)), t.Var('k', dtype), start, extent, 'temporal')


def domain(a, bounds=None):
    result = enter_axis(root_domain(), a)
    if bounds is not None:
        result = restrict(result, t.And(a.variable >= bounds[0], a.variable < bounds[1]))
    return result


def region(a, entries, effective=None, storage=None):
    effective = effective or domain(a)
    storage = storage or SourceBuffer('S', 'register', 'fp32', (10**13,)*len(entries))
    origins = tuple(scale*a.variable+offset for scale, offset, _width in entries)
    extents = tuple(width for _, _, width in entries)
    access = AccessFact(storage, 'S', 'read', tuple(map(str, origins)), tuple(map(str, origins)),
                        extents, ParticipationDomain(), 'full', 'logical_tile', 1, 1,
                        normalized_expressions=origins)
    return normalize(access, effective)


def match(a, b, writes, reads, da=None, db=None):
    da, db = da or domain(a), db or domain(b)
    return match_translated(region(a, writes, da), region(b, reads, db), a, b,
                            da.expression_context, db.expression_context)


@pytest.mark.parametrize('distance', [-2, 0, 1, 2])
def test_relative_equation_and_valid_rounds(distance):
    a, b = axis(), axis('reader')
    result = match(a, b, ((1, 0, 1),), ((1, -distance, 1),))
    assert result.kind == 'exact' and result.coordinate_delta == distance
    assert result.ordinal_delta == distance
    assert result.target_interval == (max(2, 2+distance), min(10, 10+distance))
    assert result.source_axis is a and result.target_axis is b


def test_original_origins_not_effective_minima_define_ordinals():
    a, b = axis(start=0), axis('reader', start=2)
    result = match(a, b, ((1, 0, 1),), ((1, -2, 1),))
    assert (result.coordinate_delta, result.ordinal_delta) == (2, 0)
    assert a.source != b.source  # algebra is not an execution-axis alignment
    a, b = axis(start=0, extent=10), axis('reader', start=0, extent=10)
    result = match(a, b, ((1, 0, 1),), ((1, -2, 1),), domain(a, (2, 8)), domain(b, (4, 9)))
    assert (result.coordinate_delta, result.ordinal_delta) == (2, 2)
    assert result.source_interval == (2, 7) and result.target_interval == (4, 9)


def test_negative_translation_and_multidimensional_agreement():
    a, b = axis(), axis('reader')
    result = match(a, b, ((-3, 50, 2), (2, 0, 4)), ((-3, 56, 2), (2, -4, 4)))
    assert result.kind == 'exact' and result.coordinate_delta == 2
    assert match(a, b, ((-3, 50, 2), (2, 0, 4)), ((-3, 56, 2), (2, -2, 4))).kind == 'unresolved'


@pytest.mark.parametrize('writes,reads', [(((1, 0, 3),), ((1, 0, 3),)),
    (((2, 0, 2),), ((2, 1, 2),)), (((1, 0, 1),), ((2, 0, 1),)),
    (((1, 0, 2),), ((1, 0, 1),))])
def test_partial_or_overlapping_images_are_not_called_disjoint(writes, reads):
    assert match(axis(), axis('reader'), writes, reads).kind == 'unresolved'


def test_invariant_empty_and_distinct_allocation():
    a, b = axis(), axis('reader')
    invariant = match(a, b, ((0, 3, 2),), ((0, 3, 2),))
    assert invariant.kind == 'invariant' and invariant.coordinate_delta is None
    assert match(a, b, ((1, 0, 0),), ((1, 0, 0),)).kind == 'empty'
    assert match(axis(extent=2), axis('reader', extent=2), ((1, 0, 1),), ((1, -2, 1),)).kind == 'empty'
    # Normalization may specialize a singleton axis. Do not reconstruct a
    # guessed slope from one sampled value: compare the exact constant images.
    assert match(axis(extent=1), axis('reader', extent=1), ((1, 0, 1),), ((1, -2, 1),)).kind == 'disjoint'
    assert match(axis(extent=1), axis('reader', extent=1), ((1, 0, 1),), ((1, 0, 1),)).kind == 'invariant'
    ra, rb = region(a, ((1, 0, 1),)), region(b, ((1, 0, 1),), storage=SourceBuffer('Q', 'register', 'fp32', (10**13,)))
    assert match_translated(ra, rb, a, b, domain(a).expression_context,
                            domain(b).expression_context).kind == 'disjoint'


def test_missing_range_modulo_and_finite_width_are_local_results():
    a, b = axis(), axis('reader')
    ra, rb = region(a, ((1, 0, 1),)), region(b, ((1, 0, 1),))
    assert match_translated(ra, rb, a, b, root_domain().expression_context,
                            domain(b).expression_context).kind == 'unresolved'
    modulo = replace(ra, bounds=((a.variable % 2, a.variable % 2 + 1),))
    assert match_translated(modulo, rb, a, b, domain(a).expression_context,
                            domain(b).expression_context).kind == 'unresolved'
    bad = axis(start=2**31-2, extent=2, dtype='int32')
    assert match(bad, bad, ((1, 1, 1),), ((1, 1, 1),)).kind == 'unresolved'
    wrapped = replace(region(bad, ((0, 0, 1),)),
        bounds=(((bad.variable+1)-(bad.variable+1), (bad.variable+1)-(bad.variable+1)+1),))
    assert match_translated(wrapped, wrapped, bad, bad, domain(bad).expression_context,
                            domain(bad).expression_context).kind == 'unresolved'


def test_large_round_count_stays_one_map():
    a = axis(start=3, extent=10**12)
    result = match(a, a, ((2, 0, 2),), ((2, -4, 2),))
    assert result.kind == 'exact' and result.coordinate_delta == 2
    assert result.target_interval == (5, 10**12+3)


def test_small_exact_map_oracle():
    a, b = axis(start=1, extent=4), axis('reader', start=2, extent=3)
    for step, width, offset in product((-3, -1, 1, 3), (1, 2), (-3, -2, 0, 2, 3)):
        result = match(a, b, ((step, 20, width),), ((step, 20+offset, width),))
        expected = {(i, j) for i in range(1, 5) for j in range(2, 5)
                    if step*i+20 == step*j+20+offset}
        if width > abs(step) or offset % step:
            assert result.kind == 'unresolved'
        elif not expected:
            assert result.kind == 'empty'
        else:
            assert result.kind == 'exact'
            actual = {(j-result.coordinate_delta, j) for j in range(*result.target_interval)}
            assert actual == expected
            assert all((j-b.start)-(i-a.start) == result.ordinal_delta for i, j in actual)


@pytest.mark.parametrize('distance,read_first', [(2, False), (0, False), (0, True)])
def test_unique_writer_fixture_reaches_official_pipeline(distance, read_first, monkeypatch):
    from conftest import needs_tilesight
    if needs_tilesight.args[0]: pytest.skip('needs pinned TileSight environment')
    from tilesight_for_tilelang import backend
    from tilesight_for_tilelang.emit import emit_program
    from tilesight_for_tilelang.semantics import program
    def retired(*args, **kwargs): raise AssertionError('retired version resolver called')
    for name in ('prepare_program', '_ssa', '_mark_carried', '_structure_tagged'):
        if hasattr(program, name): monkeypatch.setattr(program, name, retired)
    a = axis()
    relation = match(a, a, ((1, 0, 1),), ((1, -distance, 1),))
    assert relation.kind == 'exact' and relation.source_axis.source == relation.target_axis.source
    # Only this unique-writer fixture supplies the common axis and body order.
    # Address algebra by itself does not select a producer or grant a WAR edge.
    if read_first:
        expected = ('read', 'write', 0)  # WAR, not invented previous-round RAW
    else:
        expected = ('write', 'read', relation.ordinal_delta)
    refs = {name: Buf(name, 'register', (1,), 'fp32') for name in ('X', 'S', 'Y')}
    ops = [Op('elementwise', 'write', inputs=('X',), output='S', ops=(('add', 1., 'cuda'),),
              sources=(SourceRef(('body', 'write')),)),
           Op('elementwise', 'read', inputs=('S',), output='Y', ops=(('add', 1., 'cuda'),),
              sources=(SourceRef(('body', 'read')),))]
    if read_first: ops.reverse()
    neutral = Program(OrderedDict(cta=1), 128, {}, refs,
                      [LoopN('k', 8, None, body=ops)], (), False)
    ts = backend.load()
    emitted = emit_program(neutral, ts.sight, residency=1)
    launch = emitted.program.launches[0]
    originals = tuple(site.op for site in emitted.program.op_sites())
    # Source allocation S[0:10] includes incoming S[0:2]. Computations still
    # consume one logical element per round; no per-register layout is inferred.
    declarations = tuple(replace(buf, shape=(10,)) if buf.name in ('S', 'Y') else buf for buf in launch.buffers)
    p = ts.sight
    pipe = p.Pipeline(actors=(p.Actor('compute', tuple(replace(o, reads=(), writes=()) for o in originals)),),
        buffers=declarations, dependencies=(p.Dependency(p.EventRef(expected[0], 'done'),
            p.EventRef(expected[1], 'start'), distance=expected[2]),), stages=1)
    official = replace(emitted.program, launches=(replace(launch, buffers=declarations,
                        body=replace(launch.body, body=pipe)),))
    assert all(op.timing is None for op in originals)
    assert relation.target_interval == ((4, 10) if distance else (2, 10))
    assert list(range(a.start, relation.target_interval[0])) == ([2, 3] if distance else [])
    # Inspect actual lowered constraints with official costs, not fixed timings.
    arch = backend.arch(ts)
    analysis = backend.analyze(ts, official, arch)
    from tilesight.modeling.program.lowering import lower_launch
    from tilesight.modeling.lowering import lower_periodic
    from tilesight.modeling.program.generic_oracle import GenericOracle, BindingContext, WaveView
    lowered = lower_launch(official.launches[0], 'probe', p.WorkGroup(), backend.options(ts))
    provenance = dict(analysis.launch('main').provenance)
    oracle = GenericOracle(arch, backend.options(ts), p.Context())
    wave = WaveView(**(provenance['tail_wave_context'] or provenance['wave_context']))
    binding = BindingContext('main', 'probe', lowered.trip_counts, (), wave, 'fixture',
                             oracle.view.arch_id, 'fixture', 'fixture')
    dag = lower_periodic(lowered.kernel, 'k', oracle=oracle.bind(lowered.sites, binding, None))
    assert {(d.source, d.target, d.iteration_distance) for d in dag.dependencies} == {expected}
    assert sum(op.executed_flops for op in analysis.ops.values()) == 16
    assert analysis.launch('main').kernel_body_s > 0
