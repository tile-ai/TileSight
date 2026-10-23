"""Native access coordinates use source positions, never workload or name lookup."""
from dataclasses import replace
import json
import pytest
from conftest import needs_tilelang
from test_operation_work import native, assert_detached
from test_tile_operation_work import tile_call
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import OperandLocation
from tilesight_for_tilelang.semantics.expression_index import expression_children
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.dependency_pass import analyze_dependencies, dependency_report
from tilesight_for_tilelang.semantics.workload import extract_operation_work

pytestmark = needs_tilelang


def analyze(stmt, context=None):
    structure = analyze_structure(stmt, context)
    result = analyze_dependencies(structure, infer=False)
    assert result.access_projection.execution_status == 'completed'
    assert result.relation_status == 'not_run' and result.coverage_status == 'not_assessed'
    # Verify each location addresses the original node, including nested casts.
    uses = {(u.source, u.operand): u for u in structure.queries.index.uses}
    for site in structure.operation_sites:
        for access in site.accesses:
            fields = list(zip(access.offsets, access.offset_locations))
            fields.extend((original, OperandLocation('value', path))
                          for original, path in zip(access.extents, access.extent_paths) if path is not None)
            if access.predicate_location is not None:
                fields.append((access.predicate, access.predicate_location))
            for original, location in fields:
                selected = uses[(site.source, location.operand)].expression
                for key in location.child_path:
                    selected = dict(expression_children(selected))[key]
                assert selected.same_as(original)
    return structure, result


def test_store_indices_not_rhs_and_definition_time_aliases():
    _, t = native()
    a = t.decl_buffer((32,), 'float32', name='A')
    data = t.decl_buffer((1,), 'float32', name='accum')
    first, shadow, alias = [t.Var('i', 'int32') for _ in range(3)]
    stmt = t.SeqStmt([t.Bind(first, 2), t.Bind(alias, first), t.Bind(first, 9), t.Bind(shadow, 5),
        t.BufferStore(a, data[0] + a[shadow], [alias])])
    _, result = analyze(stmt)
    accesses = result.access_projection.accesses
    assert int(accesses[-1].offsets[0].value) == 2
    assert int(accesses[-2].offsets[0].value) == 5
    assert accesses[-1].extents[0].query_ref is None  # A synthetic unit extent.
    assert all(q.request.child_path or ':index:' in q.request.use_id
               for q in result.access_projection.queries.results)
    assert not result.issues


@pytest.mark.parametrize('extent', [1, 8])
def test_region_offsets_modulo_and_extent_keep_active_loop(extent):
    tvm, t = native()
    a = t.decl_buffer((64,), 'float32'); k = t.Var('k', 'int32'); base = t.Var('base', 'int32')
    region = t.call_intrin('handle', tvm.ir.Op.get('tl.tileop.region'), a[(base + 1) % 3], 3, 4)
    stmt = t.For(k, 0, extent, t.ForKind.SERIAL,
                 t.SeqStmt([t.Bind(base, k), tile_call('tl.tileop.copy', region, region)]))
    _, result = analyze(stmt)
    for access in result.access_projection.accesses:
        value = access.offsets[0]
        assert value.status == 'symbolic'
        assert any(v.same_as(k) for v in t.analysis.undefined_vars(value.value))
        assert int(access.extents[0].value) == 4
        assert access.description.form == 'tile_region'


def test_linear_span_and_declaration_metadata_not_reinterpreted():
    tvm, t = native()
    stride = t.Var('stride', 'int32')
    a = t.decl_buffer((4, 8), 'float32', strides=[stride, 1], elem_offset=3)
    ptr = t.call_intrin('handle', tvm.ir.Op.get('tl.access_ptr'), a[1, 2], 6, 1)
    _, result = analyze(t.SeqStmt([t.Bind(stride, 17), t.Evaluate(ptr)]))
    access, = result.access_projection.accesses
    assert access.description.form == 'linear_span'
    assert [int(v.value) for v in access.offsets] == [1, 2]
    assert [int(v.value) for v in access.extents] == [6]
    assert access.description.strides[0].same_as(stride)
    assert int(access.description.element_offset) == 3
    assert len(result.access_projection.queries.results) == 3


def test_cast_allreduce_destination_path_and_access_predicates():
    _, t = native()
    a = t.decl_buffer((8,), 'float32'); b = t.decl_buffer((8,), 'float32')
    p = t.Var('p', 'bool')
    stmt = t.SeqStmt([tile_call('tirx.tvm_thread_allreduce', 1, a[0], True, t.Cast('float64', b[3]), 0),
                     t.BufferStore(b, a[2], [5], predicate=p)])
    _, result = analyze(stmt)
    cast_access = next(a for a in result.access_projection.accesses if a.description.operand == 'arg:3')
    assert int(cast_access.offsets[0].value) == 3
    assert cast_access.description.offset_locations[0].child_path == ('arg:3', 'value', 'index:0')
    assert result.access_projection.accesses[-1].predicate.original.same_as(p)
    assert result.access_projection.accesses[-1].predicate.query_ref.endswith('/symbolic')


@pytest.mark.parametrize('supplied', [True, False])
def test_explicit_input_contents_or_local_runtime_diagnostic(supplied):
    _, t = native()
    a = t.decl_buffer((32,), 'float32'); indices = t.decl_buffer((1,), 'int32')
    context = ExpressionContext({})
    if supplied:
        context.contents[indices.data] = ((1,), ('fill', 7))
        context.content_views[indices.data] = indices
    structure, result = analyze(t.BufferStore(a, t.FloatImm('float32', 1), [indices[0]]), context)
    field = result.access_projection.accesses[-1].offsets[0]
    if supplied:
        assert field.status == 'constant' and int(field.value) == 7
    else:
        assert field.status in ('runtime', 'unresolved') and result.issues
    assert len(result.endpoints) == len(structure.operation_sites)
    # Workload remains independent of whether the coordinate can be evaluated.
    work = extract_operation_work(structure)
    assert work.operations[-1].quantities[0].formula == 4
    report = dependency_report(result)
    assert_detached(report)
    json.dumps(report)
    assert report['access_queries']['execution_status'] == 'completed'
    assert report['relation_analysis']['execution_status'] == 'not_run'


def test_bad_location_does_not_fall_back_to_equal_expression_or_variable_name():
    _, t = native()
    a = t.decl_buffer((8,), 'float32')
    structure = analyze_structure(t.BufferStore(a, t.FloatImm('float32', 2), [2]))
    site = structure.operation_sites[-1]
    for location, reason in [(None, 'access_query_location_unavailable'),
                             (OperandLocation('absent'), 'access_query_operand_unavailable'),
                             (OperandLocation('index:0', ('missing',)), 'query_child_path_invalid')]:
        access = replace(site.accesses[0], offset_locations=() if location is None else (location,))
        changed = replace(structure, operation_sites=(replace(site, accesses=(access,)),))
        result = analyze_dependencies(changed)
        assert result.access_projection.accesses[0].offsets[0].status == 'unresolved'
        assert reason in {i.code for i in result.issues}
        assert result.endpoints and not result.relations
