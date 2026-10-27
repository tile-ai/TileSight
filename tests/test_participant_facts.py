"""P1 instance specialization and precision reports, without P2 parsing."""
from dataclasses import replace
import json

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.participant_domains import participant_domain, participant_report
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, structure_report
from tilesight_for_tilelang.semantics.branch_selection import select_branches, branch_selection_report
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, analyze_pipeline_scopes, pipeline_analysis_report,
    execution_structure_report)

pytestmark = needs_tilelang


def expanded(mode='full', count=4, modulo=False):
    from tilelang import tvm
    t = tvm.tirx
    tx, j, k = (t.Var(n,'int32') for n in ('tx','j','k'))
    a = t.decl_buffer((1,), 'int32', scope='local')
    condition = tx % (j + 2) == 0 if modulo else tx < j
    body = t.IfThenElse(condition, t.BufferStore(a,t.IntImm('int32',1),[0]), None)
    body = t.For(j, 0, count, t.ForKind.SERIAL, body)
    body = t.For(k, 0, 8, t.ForKind.SERIAL, body, annotations={'tl_pipelined_num_stages': 2})
    thread = t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    structure = analyze_structure(t.AttrStmt(thread,'thread_extent',32,body))
    selected = select_branches(structure)
    p1 = normalize_execution_structure(selected, inner_loop_mode=mode)
    stores = {o.operation_id for o in p1.operations if o.site.kind == 'store'}
    instances = [i for i in p1.instances if i.source_operation_id in stores]
    return structure, selected, p1, instances


def test_actual_inner_loop_bindings_are_specialized_in_p1_and_consumed_by_p2(monkeypatch):
    _, _, p1, instances = expanded()
    assert len(instances) == 4
    assert all(len(i.bindings)==1 and str(i.bindings[0].variable)=='j' for i in instances)
    by_round = {i.bindings[0].actual_value: i.participants for i in instances}
    assert by_round[0].empty and by_round[0].precision == 'exact'
    assert all(by_round[j].box.bounds == ((0,j),) and by_round[j].precision=='exact' for j in (1,2,3))
    # P2 must not rerun the P1 specialization or the structural partitioner.
    import tilesight_for_tilelang.semantics.participant_domains as facts
    import tilesight_for_tilelang.semantics.dependencies.domains as domains
    def forbidden(*args,**kwargs):
        raise AssertionError('P2 called a participant parser')
    monkeypatch.setattr(facts,'specialize_participants',forbidden)
    monkeypatch.setattr(domains,'partition',forbidden)
    p2 = analyze_pipeline_scopes(p1)
    ops = [o for p in p2.plans for o in p.same_round.projection.operations if o.endpoint.operation.site.kind=='store']
    assert len(ops)==4
    assert sum(o.active for o in ops)==3
    assert {o.domain.box.bounds for o in ops if o.active} == {((0,1),),((0,2),),((0,3),)}


def test_representative_expansions_do_not_acquire_exact_membership():
    _, _, _, instances = expanded('cap16',20)
    assert len(instances)==16
    assert all(i.bindings[0].actual_value is None for i in instances)
    assert all(not i.participants.definite and i.participants.precision=='possible_envelope' for i in instances)


def test_multibox_specialization_retains_explicit_possible_envelope():
    _, _, _, instances = expanded(modulo=True)
    assert instances
    assert all(i.participants.precision=='possible_envelope' for i in instances)
    assert all('instance_participant_union_not_projected' in i.participants.reasons for i in instances)


def test_unknown_implicit_context_does_not_create_reliable_membership():
    from tilelang import tvm
    node=analyze_structure(tvm.tirx.Evaluate(0)).normalized_root
    domain=participant_domain(replace(node,status='unknown_context'))
    assert not domain.reliable and not domain.definite
    assert participant_report(domain)['precision']=='unavailable'


def test_precision_is_serialized_at_every_boundary():
    structure, selected, p1, instances = expanded()
    p2=analyze_pipeline_scopes(p1)
    reports=(structure_report(structure),branch_selection_report(selected),
             execution_structure_report(p1),pipeline_analysis_report(p2))
    for report in reports:
        text=json.dumps(report)
        assert 'precision' in text
    assert all('possible_envelope' in json.dumps(report) for report in reports[:2])
    p1_report=reports[2]
    store_ids={i.instance_id for i in instances}
    assert all(i['participants']['precision']=='exact' for i in p1_report['instances'] if i['instance_id'] in store_ids)


def test_structural_reports_do_not_recompute_participants(monkeypatch):
    structure, selected, _, _ = expanded()
    import tilesight_for_tilelang.semantics.participant_domains as facts
    def forbidden(*args,**kwargs):
        raise AssertionError('report reconstructed a participant analyzer')
    monkeypatch.setattr(facts, 'restore_expressions', forbidden)
    json.dumps(structure_report(structure))
    json.dumps(branch_selection_report(selected))
