"""Native relative geometry is derived from the structure-owned query result."""
import pytest
from conftest import needs_tilelang
from test_operation_work import native
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies
from tilesight_for_tilelang.semantics.dependency_pass.access_maps import normalize_access
from tilesight_for_tilelang.semantics.dependency_pass.relative import (
    Affine, Modulo, DistanceFamily, relative_overlap)

pytestmark = needs_tilelang


def maps(statement):
    structure = analyze_structure(statement)
    result = analyze_dependencies(structure, infer=False)
    endpoints = {e.endpoint_id: e for e in result.endpoints}
    normalized = [normalize_access(a, endpoints[a.endpoint_id], structure.queries.index)
                  for a in result.access_projection.accesses]
    symbols = {s.variable: s.symbol_id for s in structure.queries.index.symbols}
    return structure, result, normalized, symbols


@pytest.mark.parametrize('kind,distance', [('offset', 2), ('modulo', 3)])
def test_native_offset_and_modulo_queries_keep_loop_coordinate(kind, distance):
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((64,), 'float32')
    source, target = (k, k-2) if kind == 'offset' else (k % 3, k % 3)
    stmt = t.For(k, 5, 12, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [source]), t.Evaluate(a[target])]))
    structure, result, normalized, symbols = maps(stmt)
    left, right = normalized
    assert left.access.description is result.access_projection.accesses[0].description
    assert left.endpoint.node.context.axes[0].variable.same_as(k)
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=12)
    assert relation.status == 'exact'
    assert relation.family == (DistanceFamily(2, 2, 1, 12) if kind == 'offset' else DistanceFamily(3, 9, 3, 12))
    assert result.relation_status == 'not_run'  # Not yet producer/version inference.


@pytest.mark.parametrize('kind,distance', [('offset', 2), ('modulo', 3)])
def test_native_query_geometry_can_feed_explicit_loop_boundary(kind, distance):
    """Fixture supplies body frontiers; this is not a native tree-transfer claim."""
    from dataclasses import replace
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    from tilesight_for_tilelang.semantics.dependency_pass.regional import (
        AccessEvent, Participants, FrontierItem, OrderingBasis)
    from tilesight_for_tilelang.semantics.dependency_pass.loop_closure import (
        BoundaryPiece, LoopBoundary, close_loop)

    _, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((64,), 'float32')
    read, write = (k-2, k) if kind == 'offset' else (k % 3, k % 3)
    stmt = t.For(k, 5, 12, t.ForKind.SERIAL,
        t.SeqStmt([t.Evaluate(a[read]), t.BufferStore(a, t.FloatImm('float32', 1), [write])]))
    _, result, (reader, writer), symbols = maps(stmt)

    def piece(name, mapped):
        access = mapped.access
        event = AccessEvent(mapped.endpoint.endpoint_id, access.access_ref,
            access.description.storage_ref, access.description.view_ref, access.description.mode,
            None, Participants('test-single-issuer', Box(((0, 1),))))
        return BoundaryPiece(name, FrontierItem.initial(event), mapped.region)

    first = piece('first-write', writer)
    boundary = LoopBoundary(entry_reads=(piece('entry-read', reader),), first_writes=(first,),
                            writers=(replace(first, key='outgoing-write'),))
    closure = close_loop(boundary, symbols[k], trip_count=12,
        ordering=lambda source, target, query: OrderingBasis('common_participants', 'fixture single issuer'))
    raw = [c for c in closure.carries if c.kind == 'RAW']
    assert len(raw) == 1 and raw[0].selection == 'nearest' and raw[0].family.first == distance
    assert raw[0].source.frontier.event.endpoint == writer.endpoint.endpoint_id
    assert raw[0].target.frontier.event.endpoint == reader.endpoint.endpoint_id
    assert [(r.first, r.stop) for r in closure.incoming_reads] == [(0, distance)]
    assert result.relation_status == 'not_run'


def test_thread_expression_needs_explicit_same_participant_fact():
    tvm, t = native()
    k, tx = t.Var('k', 'int32'), t.Var('tx', 'int32')
    a = t.decl_buffer((64,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 8), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 8, t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [4*k+tx]), t.Evaluate(a[4*k+tx])])))
    _, _, (left, right), symbols = maps(stmt)
    assert relative_overlap(left.region, right.region, symbols[k], trip_count=8).status == 'unresolved'
    assert relative_overlap(left.region, right.region, symbols[k], trip_count=8,
                            equal_symbols=(symbols[tx],)).status == 'empty'


@pytest.mark.parametrize('kind', ['overflow', 'narrow', 'nonlinear', 'runtime'])
def test_unsupported_coordinates_retained_without_disjointness(kind):
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((512,), 'float32'); data = t.decl_buffer((1,), 'int32')
    if kind == 'overflow':
        over = t.Add(k, t.IntImm('int32', 2147483647))
        index = t.Sub(over, over)
    elif kind == 'narrow':
        index = t.Cast('int8', k)
    elif kind == 'nonlinear':
        index = k * k
    else:
        index = data[0]
    _, _, normalized, symbols = maps(t.For(k, 0, 256, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [index]), t.Evaluate(a[index])])))
    left, right = normalized
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=256)
    assert relation.status == 'unresolved'
    assert left.region.dimensions[0].start is None
    assert relation.family.contains(1)


def test_safe_widening_cast_and_declared_linear_span():
    tvm, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((8,), 'float32')
    ptr = t.call_intrin('handle', tvm.ir.Op.get('tl.access_ptr'), a[k], 4, 1)
    _, _, normalized, symbols = maps(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.Evaluate(a[t.Cast('int64', k)]), t.Evaluate(ptr)])))
    widened, span = normalized
    assert widened.region.dimensions[0].start == Affine(((symbols[k], 1),))
    assert span.access.description.form == 'linear_span'
    assert span.region.dimensions == () and 'region_form_unresolved' in span.region.reasons
    assert relative_overlap(span.region, span.region, symbols[k], trip_count=8).status == 'unresolved'


@pytest.mark.parametrize('kind', ['zero_stride', 'overlapping_strides', 'outside_axis', 'symbolic_offset'])
def test_unverified_layout_never_prunes_logically_disjoint_rounds(kind):
    _, t = native()
    k = t.Var('k', 'int32')
    if kind == 'zero_stride':
        a = t.decl_buffer((8,), 'float32', strides=[0])
        source = target = [k]
    elif kind == 'overlapping_strides':
        a = t.decl_buffer((8, 8), 'float32', strides=[1, 1])
        source, target = [k, 1], [k, 0]
    elif kind == 'outside_axis':
        a = t.decl_buffer((8, 4), 'float32')
        source, target = [k, 4], [k, 0]
    else:
        a = t.decl_buffer((8,), 'float32', elem_offset=-k)
        source = target = [k]
    _, _, (left, right), symbols = maps(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), source), t.Evaluate(t.BufferLoad(a, target))])))
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=8)
    assert relation.status == 'unresolved' and relation.family.contains(1)
    assert not left.region.frame_basis or not right.region.frame_basis
    assert left.access.description.buffer.same_as(a)


def test_compact_multidimensional_coordinate_frame_in_declared_bounds():
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((16, 4), 'float32')
    _, _, (left, right), symbols = maps(t.For(k, 2, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [k, 1]), t.Evaluate(a[k-1, 1])])))
    assert left.region.frame_basis == right.region.frame_basis == 'compact_in_bounds_literal_shape_constant_offset'
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=8)
    assert relation.status == 'exact' and relation.family == DistanceFamily(1, 1, 1, 8)


def test_opposite_branch_arms_keep_separate_iteration_conditions():
    _, t = native()
    k = t.Var('k', 'int32'); p = t.Var('p', 'bool'); a = t.decl_buffer((2,), 'float32')
    _, _, (left, right), symbols = maps(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(p, t.BufferStore(a, t.FloatImm('float32', 1), [k % 2]), t.Evaluate(a[k % 2]))))
    assert left.endpoint.node.context.predicates and right.endpoint.node.context.predicates
    # This is geometry at i and i+d, not conjunction of same-iteration if arms.
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=8)
    assert relation.status == 'exact' and relation.family == DistanceFamily(2, 6, 2, 8)
    assert left.endpoint.node.occurrence != right.endpoint.node.occurrence


@pytest.mark.parametrize('shape,strides', [
    ((16, 4), (4, 1)),       # Explicit contiguous layout.
    ((16, 4), (8, 1)),       # Row padding.
    ((16, 4), (1, 16)),      # Transposed storage order.
    ((16,), (3,)),           # Non-unit one-dimensional stride.
    ((16, 1, 4), (4, 1, 1)), # Singleton axis must not contribute to the span.
])
def test_positive_separated_strides_preserve_symbolic_coordinates(shape, strides):
    _, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer(shape, 'float32', strides=strides, elem_offset=7)
    tail = [0] * (len(shape) - 1)
    _, _, (left, right), symbols = maps(t.For(k, 2, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [k, *tail]),
                   t.Evaluate(t.BufferLoad(a, [k-1, *tail]))])))
    assert not left.region.reasons and not right.region.reasons
    assert left.region.frame_basis == right.region.frame_basis == 'explicit_strides_in_bounds_separated_span_constant_offset'
    assert left.region.dimensions[0].start == Affine(((symbols[k], 1),))
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=8)
    assert relation.status == 'exact' and relation.family == DistanceFamily(1, 1, 1, 8)


@pytest.mark.parametrize('kind', ['negative', 'symbolic', 'overlap', 'equal', 'outside', 'rank'])
def test_explicit_strides_without_injective_in_bounds_map_stay_local(kind):
    from dataclasses import replace
    _, t = native()
    k = t.Var('k', 'int32')
    strides = {'negative': (-4, 1), 'symbolic': (t.Var('s', 'int32'), 1),
               'overlap': (2, 1), 'equal': (1, 1)}.get(kind, (4, 1))
    a = t.decl_buffer((16, 4), 'float32', strides=strides)
    j = 4 if kind == 'outside' else 0
    structure, _, normalized, symbols = maps(t.For(k, 2, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [k, j]), t.Evaluate(a[k-1, 0])])))
    left, right = normalized
    if kind == 'rank':
        access = replace(left.access, description=replace(left.access.description, strides=(t.IntImm('int32', 1),)))
        left = normalize_access(access, left.endpoint, structure.queries.index)
    assert not left.region.frame_basis
    relation = relative_overlap(left.region, right.region, symbols[k], trip_count=8)
    assert relation.status == 'unresolved' and relation.family.contains(1)


def test_injective_explicit_views_do_not_imply_cross_view_equivalence():
    _, t = native()
    k = t.Var('k', 'int32')
    a = t.decl_buffer((16, 4), 'float32', strides=(4, 1))
    b = t.decl_buffer((16, 4), 'float32', data=a.data, strides=(1, 16))
    _, _, (left, right), symbols = maps(t.For(k, 2, 8, t.ForKind.SERIAL,
        t.SeqStmt([t.BufferStore(a, t.FloatImm('float32', 1), [k, 0]), t.Evaluate(b[k-1, 0])])))
    assert left.region.frame_basis and right.region.frame_basis
    assert left.region.storage == right.region.storage and left.region.view != right.region.view
    assert relative_overlap(left.region, right.region, symbols[k], trip_count=8).status == 'unresolved'


def test_strided_tile_region_extent_participates_in_bounds_check():
    from test_operation_work import region
    tvm, t = native()
    a = t.decl_buffer((8, 4), 'float32', strides=(8, 1))
    stmt = t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.fill'),
        region(a), t.FloatImm('float32', 0)))
    _, _, (mapped,), _ = maps(stmt)
    assert mapped.access.description.form == 'tile_region'
    assert mapped.region.frame_basis and not mapped.region.reasons
    assert tuple(d.extent for d in mapped.region.dimensions) == (8, 4)
    from dataclasses import replace
    access = replace(mapped.access, extents=(replace(mapped.access.extents[0], value=9, status='constant'),
                                             mapped.access.extents[1]))
    structure = analyze_structure(stmt)
    assert not normalize_access(access, mapped.endpoint, structure.queries.index).region.frame_basis
