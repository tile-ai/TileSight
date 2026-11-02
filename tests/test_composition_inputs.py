"""Analyzed loops share one P3 contract irrespective of their source solver."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from test_region_layout import analysis, node
from tilesight_for_tilelang.semantics.scheduling_plan.composition.inputs import (
    AnalyzedLoopInput, prepare_loop_inputs)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.reduction import reduce_regions
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Pipeline


@pytest.mark.parametrize('origin', ['pipelined', 'innermost_serial', 'finite_reference'])
def test_solver_origin_does_not_change_reduction_or_duplicate_header(origin):
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('header',))
    root = node('root', 'sequence', (('0', node('before', ops=('before',))),
                                    ('1', loop), ('2', node('after', ops=('after',)))))
    p2 = analysis(root)
    product = AnalyzedLoopInput('solved', 'boundary', origin, ('header',), ('source',),
        Pipeline('solved', ('instance:0', 'instance:1'), (), None), 1)
    result = reduce_regions(p2, loop_inputs=(product,))
    assert [item.kind for item in result.chains[result.root_chain].items] == [
        'operations', 'operations', 'loop_boundary', 'operations']
    compressed, = result.loops.values()
    assert compressed.p2_scope_ref == 'solved'
    assert compressed.header_instance_ids == ('header',)
    assert compressed.body_instance_ids == ('source',)
    assert compressed.body_chain is None
    assert {entry.instance_id for entry in result.ownership} == {'before', 'header', 'source', 'after'}
    assert result.loop_inputs[0].pipeline.operations == ('instance:0', 'instance:1')


def test_intake_preserves_ws_source_ownership_separately_from_execution_ids():
    boundary = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('setup',))
    p2 = analysis(boundary)
    p2 = replace(p2, execution=replace(p2.execution,
        ws_scopes=(NS(scope_id='scope', boundary_ref='boundary'),)))
    projection = NS(scope_id='scope', pipeline=Pipeline('scope', ('derived',), (), None),
        origin='test_projection', trip_count=7, coordinate_ref='loop:source',
        operations=(NS(instance_id='derived'),), external_instances=('incoming',),
        requirements=(('scope', 'pending'),), report={'status': 'diagnosed'})
    product, = prepare_loop_inputs(p2, (projection,))
    assert product.body_instance_ids == ('setup', 'source')
    assert not product.header_instance_ids
    assert product.external_instances == ('incoming',)
    assert product.requirements == projection.requirements
    assert product.findings is projection.report
    assert product.trip_count == 7 and product.coordinate_ref == 'loop:source'
    result = reduce_regions(p2, loop_inputs=(product,))
    assert all(owner.placement == 'p2_body' for owner in result.ownership)
    with pytest.raises(ValueError, match='duplicate analyzed loop'):
        prepare_loop_inputs(p2, (projection, projection))


def test_intake_cannot_drop_original_body_ownership():
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),))
    product = AnalyzedLoopInput('solved', 'boundary', 'finite_reference', (), (),
        Pipeline('solved', ('derived',), (), None), 1)
    with pytest.raises(ValueError, match='body/header binding'):
        reduce_regions(analysis(loop), loop_inputs=(product,))


def test_body_operation_cannot_be_hoisted_into_header():
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('header',))
    product = AnalyzedLoopInput('solved', 'boundary', 'finite_reference', ('source',), ('header',),
        Pipeline('solved', ('derived',), (), None), 1)
    with pytest.raises(ValueError, match='body/header binding'):
        reduce_regions(analysis(loop), loop_inputs=(product,))


def test_common_reports_keep_input_counts_and_requirements():
    from test_chain_analysis import solve, op
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.reduction_reporting import reduction_report
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import assemble_chains, composition_report
    loop = node('k', 'serial_loop', (('body', node('work', ops=('work',))),))
    b = solve(node('root', 'sequence', (('0', node('before', ops=('before',))), ('1', loop))), [op('before')], (loop,))
    original, = b.layout.loop_inputs
    requirement = ('k', 'unresolved_protocol')
    product = replace(original, origin='finite_reference', requirements=(requirement,),
        inherited_report=dict(scope_id=original.scope_id, findings=(requirement,)))
    layout = replace(b.layout, loop_inputs=(product,))
    b = replace(b, layout=layout)
    a_report = reduction_report(layout)
    c_report = composition_report(assemble_chains(layout, b))
    assert a_report['summary']['analyzed_loop_count'] == 1
    assert c_report['summary']['analyzed_loop_count'] == 1
    assert c_report['summary']['target_projection_status'] == 'pending'
    assert c_report['summary']['inherited_requirement_count'] == 1
    assert list(requirement) in c_report['target_requirements']


def test_unprojected_input_keeps_source_ownership_and_blocks_partial_latency():
    import json
    from unittest.mock import patch
    from test_chain_analysis import solve, op
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import assemble_chains
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.structure import finalize_structure
    from tilesight_for_tilelang.semantics.program_binding.analysis import analyze_table
    loop = node('k', 'serial_loop', (('body', node('work', ops=('work',))),))
    b = solve(node('root', 'sequence', (('0', node('before', ops=('before',))), ('1', loop))), [op('before')], (loop,))
    original, = b.layout.loop_inputs
    product = replace(original, pipeline=None, trip_count=None, coordinate_ref=None,
        requirements=(('k', 'backend_template_pending'),), external_instances=('external-work',),
        findings={'symbolic_records': ['work']})
    layout = replace(b.layout, loop_inputs=(product,))
    table = finalize_structure(assemble_chains(layout, replace(b, layout=layout)))
    assert table.root.children[-1].kind == 'deferred'
    record = json.loads(dict(table.ledger)['unprojected_input:' + product.scope_id])
    assert record['body_instance_ids'] == list(product.body_instance_ids)
    assert record['external_instances'] == ['external-work']
    assert ('k', 'backend_template_pending') in table.requirements
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import ProgramTable, Region
    pending_table = ProgramTable('test', Region('root','deferred'), (), (), requirements=table.requirements)
    sight = NS(analyze=lambda *a, **kw: (_ for _ in ()).throw(AssertionError('partial latency must not run')))
    with patch('tilesight_for_tilelang.semantics.program_binding.analysis.bind_operations',
               return_value=NS(operations={}, requirements=(), assumptions=())):
        result = analyze_table(pending_table, NS(sight=sight), None)
    assert result.result is None and result.requirements


def test_unprojected_input_rejects_executable_placeholder():
    with pytest.raises(ValueError, match='unprojected analyzed loop'):
        AnalyzedLoopInput('s','b','generic',(),(),None,1,requirements=(('s','pending'),))
    with pytest.raises(ValueError, match='unprojected analyzed loop'):
        AnalyzedLoopInput('s','b','generic',(),(),None,None)
