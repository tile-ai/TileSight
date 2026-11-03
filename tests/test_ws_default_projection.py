from types import SimpleNamespace as NS
from unittest.mock import patch
import pytest

from test_ws_periodic_templates import plan
from tilesight_for_tilelang.semantics.ws_projection.timing import project_timing
from tilesight_for_tilelang.semantics.ws_projection.periodic import PeriodicProduct


def attach_disabled_workload_binding(p, ledger, *, average=None):
    from tilesight_for_tilelang.semantics.ws_projection.work import bind_symbolic_work
    original = bind_symbolic_work(p, ledger)
    if average is None:
        average = NS(enabled=False,status='not_applicable',operations=(),issues=())
    p.workload_binding = NS(original=original,average=average,links=(),issues=())
    return p


def test_default_projection_never_calls_finite_reference_or_fabricates_loop_one():
    p = plan()
    p.relations = p.boundaries = ()
    p.diagnostics = p.assumptions = ()
    p.backend_readiness = 'ready_for_ws_projection'
    p.prepared = NS(diagnostics=(), handoff_groups=(NS(group_id='logical', loop_refs=('producer',)),))
    rows = tuple(NS(instance_id=e.endpoint_ref, source_id='copy', loop_ref='producer',
        invocation_count=None, total_quantities=(), issues=(), assumptions=(),
        variable_quantities=False, multiplicity=(1,1)) for e in p.events)
    ledger = NS(scope_id=p.scope_id, rows=rows, external_references=(), status='complete')
    attach_disabled_workload_binding(p, ledger)
    with patch('tilesight_for_tilelang.semantics.ws_projection.finite.build_finite_mapping', side_effect=AssertionError), \
         patch('tilesight_for_tilelang.semantics.ws_projection.finite_reference.project_timing', side_effect=AssertionError), \
         patch('tilesight_for_tilelang.semantics.ws_projection.periodic.project_periodic',
               return_value=PeriodicProduct(requirements=(('test','incomplete_input'),))):
        result = project_timing(p, ledger, None, None)
    assert result.origin == 'ws_symbolic'
    assert result.pipeline is result.trip_count is result.coordinate_ref is None
    assert not result.operations and result.requirements
    assert result.report['summary']['finite_main_loop_materialized'] is False
    assert result.report['summary']['work_status'] == 'complete'
    assert (p.scope_id, 'periodic_conversion_pending') in result.requirements
    assert result.report['normalized_relations']['families']
    assert result.report['symbolic_work']['events']


def test_output_consumes_attached_work_and_preserves_global_average_findings():
    p=plan();p.relations=p.boundaries=();p.diagnostics=p.assumptions=()
    p.backend_readiness='ready_for_ws_projection'
    p.prepared=NS(diagnostics=(),handoff_groups=(NS(group_id='logical',loop_refs=('producer',)),))
    rows=tuple(NS(instance_id=e.endpoint_ref,source_id='copy',loop_ref='producer',invocation_count=None,
        total_quantities=(),issues=(),assumptions=(),variable_quantities=False,multiplicity=(1,1)) for e in p.events)
    ledger=NS(scope_id=p.scope_id,rows=rows,external_references=(),status='complete')
    attach_disabled_workload_binding(p,ledger,average=NS(enabled=True,status='partial',operations=(),
        issues=(('unmapped','prepared_work_identity_missing'),)))
    with patch('tilesight_for_tilelang.semantics.ws_projection.periodic.project_periodic',
               return_value=PeriodicProduct(requirements=(('test','incomplete_input'),))):
        result=project_timing(p,ledger,None,None)
    assert result.report['workload_binding']['average_issues']==[['unmapped','prepared_work_identity_missing']]
    assert result.report['workload_binding']['semantic_analysis']=='unchanged'


def test_single_observation_reports_too_small_without_downstream_coordinate_noise():
    p=plan(3);p.relations=p.boundaries=();p.diagnostics=p.assumptions=()
    p.backend_readiness='ready_for_ws_projection'
    p.prepared=NS(diagnostics=(),handoff_groups=(NS(group_id='logical',loop_refs=('producer',)),))
    rows=tuple(NS(instance_id=e.endpoint_ref,source_id='copy',loop_ref='producer',invocation_count=None,
        total_quantities=(),issues=(),assumptions=(),variable_quantities=False,multiplicity=(1,1))
        for e in p.events)
    ledger=NS(scope_id=p.scope_id,rows=rows,external_references=(),status='complete')
    attach_disabled_workload_binding(p, ledger)
    with patch('tilesight_for_tilelang.semantics.ws_projection.periodic.project_periodic',
               side_effect=AssertionError('too-small periodic input must stop before conversion')):
        result=project_timing(p,ledger,None,None)
    assert result.requirements == ((p.scope_id,'periodic_model_minimum_observations_not_met'),)
    assert result.report['backend_diagnostics'] == []
    assert result.report['periodic_conversion']['requirements'] == [
        ['periodic_model_minimum_observations_not_met',['barrier:f'],1,2]]
    assert 'symbolic_coordinate_inventory_pending' not in {reason for _,reason in result.requirements}
    assert 'symbolic_relation_projection_pending' not in {reason for _,reason in result.requirements}


def test_projection_rejects_missing_p2_workload_binding():
    p=plan();p.relations=p.boundaries=();p.diagnostics=p.assumptions=()
    p.backend_readiness='ready_for_ws_projection'
    p.prepared=NS(diagnostics=(),handoff_groups=(NS(group_id='logical',loop_refs=('producer',)),))
    ledger=NS(scope_id=p.scope_id,rows=(),external_references=(),status='complete')
    with pytest.raises(ValueError,match='P2 workload binding'):
        project_timing(p,ledger,None,None)
