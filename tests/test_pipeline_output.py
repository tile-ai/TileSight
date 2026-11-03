"""Analyzed loops share one P3 contract irrespective of their source solver."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from test_region_layout import analysis, node
from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import (
    PipelinePlan, PipelineOutput, assemble_pipeline_output)
from tilesight_for_tilelang.semantics.scheduling_plan.composition.reduction import reduce_regions
from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Pipeline


@pytest.mark.parametrize('origin', ['pipelined', 'innermost_serial', 'finite_reference'])
def test_solver_origin_does_not_change_reduction_or_duplicate_header(origin):
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('header',))
    root = node('root', 'sequence', (('0', node('before', ops=('before',))),
                                    ('1', loop), ('2', node('after', ops=('after',)))))
    p2 = analysis(root)
    product = PipelinePlan('solved', 'boundary', origin, ('header',), ('source',),
        Pipeline('solved', ('instance:0', 'instance:1'), (), None), 1)
    result = reduce_regions(PipelineOutput(p2.execution,(product,),outside_instances=tuple(i for i in p2.execution.instances if i.instance_id not in product.body_instance_ids)))
    assert [item.kind for item in result.chains[result.root_chain].items] == [
        'operations', 'operations', 'loop_boundary', 'operations']
    compressed, = result.loops.values()
    assert compressed.p2_scope_ref == 'solved'
    assert compressed.header_instance_ids == ('header',)
    assert compressed.body_instance_ids == ('source',)
    assert compressed.body_chain is None
    assert {entry.instance_id for entry in result.ownership} == {'before', 'header', 'source', 'after'}
    assert result.pipeline_output.plans[0].pipeline.operations == ('instance:0', 'instance:1')
    boundary = result.pipeline_output.plans[0].boundary
    assert [(x.operation_ref, x.event) for x in boundary.entry_frontier] == [
        ('instance:0', 'start'), ('instance:1', 'start')]
    assert [(x.operation_ref, x.event) for x in boundary.exit_frontier] == [
        ('instance:0', 'done'), ('instance:1', 'done')]
    assert result.loops['loop:boundary'].boundary is boundary


def test_common_boundary_uses_only_same_round_edges_and_keeps_protocol_state():
    from tilesight_for_tilelang.semantics.model_facts import Dependency
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import pipeline_boundary
    pipeline = Pipeline('p', ('a', 'b', 'c', 'd'), (
        Dependency('a', 'done', 'b', 'start', 0),
        Dependency('b', 'start', 'c', 'start', 0),
        Dependency('c', 'done', 'd', 'start', 0),
        Dependency('b', 'done', 'a', 'start', 1),
    ))
    boundary = pipeline_boundary(pipeline,
        entry_protocol=({'requirement': 'initial_queue'},),
        exit_protocol=({'status': 'uncommitted'},))
    assert [(x.operation_ref, x.event) for x in boundary.entry_frontier] == [
        ('a', 'start')]
    assert [(x.operation_ref, x.event) for x in boundary.exit_frontier] == [
        ('b', 'done'), ('d', 'done')]
    assert boundary.entry_protocol_requirements == ({'requirement': 'initial_queue'},)
    assert boundary.exit_protocol_requirements == ({'status': 'uncommitted'},)


def test_intake_preserves_ws_source_ownership_separately_from_execution_ids():
    boundary = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('setup',))
    p2 = analysis(boundary)
    p2 = replace(p2, execution=replace(p2.execution,
        ws_scopes=(NS(scope_id='scope', boundary_ref='boundary'),)))
    projection = NS(scope_id='scope', pipeline=Pipeline('scope', ('derived',), (), None),
        origin='test_projection', trip_count=7, coordinate_ref='loop:source',
        operations=(NS(instance_id='derived'),), external_instances=('incoming',),
        requirements=(('scope', 'pending'),), report={'status': 'diagnosed'})
    product, = assemble_pipeline_output(p2, (projection,)).plans
    assert product.body_instance_ids == ('setup', 'source')
    assert not product.header_instance_ids
    assert product.external_instances == ('incoming',)
    assert product.requirements == projection.requirements
    assert product.findings is projection.report
    assert product.trip_count == 7 and product.coordinate_ref == 'loop:source'
    result = reduce_regions(PipelineOutput(p2.execution,(product,),outside_instances=tuple(i for i in p2.execution.instances if i.instance_id not in product.body_instance_ids)))
    assert all(owner.placement == 'p2_body' for owner in result.ownership)
    with pytest.raises(ValueError, match='duplicate WS projection'):
        assemble_pipeline_output(p2, (projection, projection))


def test_intake_cannot_drop_original_body_ownership():
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),))
    product = PipelinePlan('solved', 'boundary', 'finite_reference', (), (),
        Pipeline('solved', ('derived',), (), None), 1)
    with pytest.raises(ValueError, match='body/header binding'):
        reduce_regions(PipelineOutput(analysis(loop).execution,(product,),outside_instances=()))


def test_body_operation_cannot_be_hoisted_into_header():
    loop = node('boundary', 'ws_scope', (('body', node('work', ops=('source',))),), ('header',))
    product = PipelinePlan('solved', 'boundary', 'finite_reference', ('source',), ('header',),
        Pipeline('solved', ('derived',), (), None), 1)
    with pytest.raises(ValueError, match='body/header binding'):
        reduce_regions(PipelineOutput(analysis(loop).execution,(product,),outside_instances=()))


def test_common_reports_keep_input_counts_and_requirements():
    from test_chain_analysis import solve, op
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.reduction_reporting import reduction_report
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.assembly import assemble_chains, composition_report
    loop = node('k', 'serial_loop', (('body', node('work', ops=('work',))),))
    b = solve(node('root', 'sequence', (('0', node('before', ops=('before',))), ('1', loop))), [op('before')], (loop,))
    original, = b.layout.pipeline_output.plans
    requirement = ('k', 'unresolved_protocol')
    product = replace(original, origin='finite_reference', requirements=(requirement,),
        inherited_report=dict(scope_id=original.scope_id, findings=(requirement,)))
    layout = replace(b.layout, pipeline_output=replace(b.layout.pipeline_output,plans=(product,)))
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
    original, = b.layout.pipeline_output.plans
    product = replace(original, pipeline=None, trip_count=None, coordinate_ref=None,
        requirements=(('k', 'backend_template_pending'),), external_instances=('external-work',),
        findings={'symbolic_records': ['work']}, boundary=None)
    layout = replace(b.layout, pipeline_output=replace(b.layout.pipeline_output,plans=(product,)))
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
    with pytest.raises(ValueError, match='unprojected pipeline'):
        PipelinePlan('s','b','generic',(),(),None,1,requirements=(('s','pending'),))
    with pytest.raises(ValueError, match='unprojected pipeline'):
        PipelinePlan('s','b','generic',(),(),None,None)


def test_p3_rejects_raw_analysis_and_second_input():
    raw = analysis(node('root'))
    with pytest.raises(TypeError, match='final PipelineOutput'):
        reduce_regions(raw)
    with pytest.raises(TypeError, match='loop_inputs'):
        reduce_regions(assemble_pipeline_output(raw), loop_inputs=())


def test_mixed_output_preserves_ownership_and_does_not_branch_on_origin():
    ordinary = node('ordinary','serial_loop',(('body',node('ordinary_body',ops=('o',))),),('h',))
    ws = node('ws','ws_scope',(('body',node('ws_body',ops=('w',))),),('setup',))
    root = node('outer','serial_loop',(('body',node('chain','sequence',(
        ('0',ordinary),('1',ws),('2',node('after',ops=('tail',)))))),))
    raw = analysis(root,(ordinary,))
    raw = replace(raw,execution=replace(raw.execution,ws_scopes=(NS(scope_id='ws',boundary_ref='ws'),)))
    for origin in ('ws','ws_persistent'):
        projection = NS(scope_id='ws',origin=origin,pipeline=Pipeline('ws_body',('derived',),()),
            trip_count=7,coordinate_ref='logical',operations=(NS(instance_id='derived'),),
            external_instances=('h',),requirements=(),report={'assumptions':['average']})
        output = assemble_pipeline_output(raw,(projection,))
        assert all(type(p) is PipelinePlan for p in output.plans)
        assert [i.instance_id for i in output.outside_instances] == ['h','tail']
        layout = reduce_regions(output)
        assert len(layout.loops) == 3
        assert layout.loops['loop:ws'].parent_loop == 'loop:outer'
        assert layout.loops['loop:ordinary'].parent_loop == 'loop:outer'
        assert output.plans[1].pipeline is projection.pipeline
        assert output.plans[1].findings is projection.report
        assert output.plans[1].external_instances == ('h',)


def test_missing_ws_projection_keeps_solver_report_and_does_not_drop_scope():
    from unittest.mock import patch
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import pipeline_output_report
    ws = node('ws','ws_scope',(('body',node('body',ops=('w',))),))
    raw = analysis(ws)
    scope = NS(scope_id='s',boundary_ref='ws',diagnostics=('prepared_gap',),assumptions=('prepared_assumption',))
    raw = replace(raw,execution=replace(raw.execution,ws_scopes=(scope,)),ws_plans=(NS(scope_id='s'),))
    evidence = {'diagnostics':['protocol_gap'],'assumptions':['conservative'], 'prepared':['prepared_gap']}
    with patch('tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.reporting.ws_dependency_report',return_value=evidence):
        output = assemble_pipeline_output(raw)
    assert not output.outside_instances and len(output.plans) == 1
    plan, = output.plans
    assert plan.pipeline is None and plan.findings is evidence
    assert plan.inherited_report['source_report'] is evidence
    report = pipeline_output_report(output)
    assert report['summary']['unprojected_count'] == 1
    assert report['plans'][0]['findings']['assumptions'] == ['conservative']
    no_solver = assemble_pipeline_output(replace(raw,ws_plans=()))
    assert no_solver.plans[0].findings['prepared_diagnostics'] == ['prepared_gap']
    assert no_solver.plans[0].findings['prepared_assumptions'] == ['prepared_assumption']


def test_known_body_and_coordinate_survive_unknown_count():
    loop = node('k','serial_loop',(('body',node('body',ops=('a','b'))),))
    from tilesight_for_tilelang.semantics.model_facts import Dependency
    dep = Dependency('a','done','b','start',1)
    plan = PipelinePlan('k','k','ordinary',(),('a','b'),Pipeline('p',('a','b'),(dep,)),
        None,coordinate_ref='loop:k',requirements=(('k','count_unknown'),))
    output = PipelineOutput(analysis(loop).execution,(plan,))
    assert reduce_regions(output).pipeline_output.plans[0].pipeline.dependencies == (dep,)
    assert output.plans[0].coordinate_ref == 'loop:k'


def test_extra_projection_and_duplicate_execution_identity_rejected():
    raw = analysis(node('root'))
    with pytest.raises(ValueError, match='unowned WS'):
        assemble_pipeline_output(raw,(NS(scope_id='foreign'),))
    nodes = tuple(node('l'+str(i),'serial_loop',(('body',node('b'+str(i),ops=('s'+str(i),))),)) for i in range(2))
    raw = analysis(node('root','sequence',tuple((str(i),n) for i,n in enumerate(nodes))))
    plans = tuple(PipelinePlan(n.node_id,n.node_id,'ordinary',(),('s'+str(i),),Pipeline('p'+str(i),('duplicate',),()),2)
                  for i,n in enumerate(nodes))
    with pytest.raises(ValueError,match='execution operation identity'):
        PipelineOutput(raw.execution,plans)
