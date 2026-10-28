"""P1 owns each selected operation without inventing schedule or work."""
import json

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan import (
    normalize_execution_structure, execution_structure_report)
from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
from tilesight_for_tilelang.semantics.branch_selection import select_branches, branch_selection_report


def native():
    from tilelang import tvm
    return tvm, tvm.tirx


def run(stmt, mode="cap16"):
    selected = select_branches(analyze_structure(stmt))
    before = json.dumps(branch_selection_report(selected), sort_keys=True)
    result = normalize_execution_structure(selected, inner_loop_mode=mode)
    report = execution_structure_report(result)
    assert json.dumps(branch_selection_report(selected), sort_keys=True) == before
    assert len(result.operations) == len(selected.operation_sites)
    assert len({o.operation_id for o in result.operations}) == len(result.operations)
    assert report['summary']['program_emission'] == 'not_assessed'
    return result, report


def tree(node):
    yield node
    for _, child in node.children:
        yield from tree(child)


@needs_tilelang
@pytest.mark.parametrize('stages,kind', [(None, 'serial_loop'), (0, 'pipeline_loop'), (3, 'pipeline_loop')])
def test_native_temporal_loop_classification(stages, kind):
    _, t = native()
    k = t.Var('k', 'int32'); a = t.decl_buffer((4,), 'float32', scope='local')
    annotations = {} if stages is None else {'tl_pipelined_num_stages': t.IntImm('int32', stages)}
    result, report = run(t.For(k, 2, 4, t.ForKind.SERIAL, t.BufferStore(a, t.FloatImm('float32', 1), [0]), annotations=annotations))
    assert result.root.kind == kind
    assert report['target_tree']['loop']['numeric_minimum'] == 2
    assert not report['diagnostics']


@needs_tilelang
def test_source_expression_sites_do_not_become_serial_children():
    _, t = native(); a = t.decl_buffer((2,), 'float32')
    result, _ = run(t.BufferStore(a, a[0] + a[1], [0]))
    assert result.root.kind == 'operation'
    assert len(result.root.operations) > 1 and not result.root.children


@needs_tilelang
def test_element_domain_is_preserved_without_temporal_multiplication():
    _, t = native(); i = t.Var('i', 'int32'); a = t.decl_buffer((8,), 'float32')
    result, report = run(t.For(i, 0, 8, t.ForKind.PARALLEL, t.BufferStore(a, a[i] * 2, [i])))
    assert result.root.kind == 'element_domain'
    assert all(o.disposition == 'retained' for o in result.operations)
    assert all(o['execution_domain'][0]['execution'] == 'parallel_element' for o in report['operations'])
    assert report['target_tree']['loop']['numeric_extent'] == 8
    assert all(i.cost_weight == (1, 1) for i in result.instances)


@needs_tilelang
def test_slot_branch_remains_local_with_both_arms_and_symbolic_loop():
    _, t = native(); k = t.Var('k', 'int32'); a = t.decl_buffer((2,), 'float32', scope='shared')
    result, report = run(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.IfThenElse(k % 2 == 0, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                     t.BufferStore(a, t.FloatImm('float32', 2), [1]))))
    retained = [n for n in tree(result.root) if n.kind == 'guarded_group']
    assert len(retained) == 1
    assert report['summary']['diagnostic_codes'] == {'guarded_projection_pending': 1}
    assert sum(o.site.kind == 'store' for o in result.operations) == 2
    assert result.root.kind == 'serial_loop'
    assert retained[0].original.execution_condition.coordinate_kinds == ('loop',)


@needs_tilelang
def test_serial_inside_pipeline_expands_but_external_serial_does_not():
    _, t = native(); k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((8,), 'float32', scope='local')
    write = t.BufferStore(a, t.FloatImm('float32', 1), [j])
    inner = t.For(j, 2, 4, t.ForKind.SERIAL, write)
    outer = t.For(k, 0, 8, t.ForKind.SERIAL, inner,
                  annotations={'tl_pipelined_num_stages': 2})
    result, _ = run(t.SeqStmt([outer, inner]))
    assert result.root.children[0][1].kind == 'pipeline_loop'
    assert result.root.children[1][1].kind == 'serial_loop'
    assert len(result.expansions) == 1
    assert [i.bindings[-1].actual_value for i in result.instances if i.bindings and i.source_operation_id.startswith('operation:')] == [2, 3, 4, 5]
    assert len(result.operations) == 2 and len(result.instances) == 5


@needs_tilelang
def test_genuinely_nested_pipeline_stays_local():
    _, t = native(); k, j = t.Var('k', 'int32'), t.Var('j', 'int32')
    a = t.decl_buffer((1,), 'float32', scope='local')
    inner = t.For(j, 0, 4, t.ForKind.SERIAL, t.BufferStore(a, t.FloatImm('float32', 1), [0]),
                  annotations={'tl_pipelined_num_stages': 2})
    result, report = run(t.For(k, 0, 8, t.ForKind.SERIAL, inner, annotations={'tl_pipelined_num_stages': 2}))
    assert result.root.kind == 'pipeline_loop'
    assert report['summary']['diagnostic_codes'] == {'nested_pipeline_deferred': 1}
    assert len(result.pipeline_scopes) == 2


@needs_tilelang
def test_ws_is_recognized_before_role_conversion():
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    tvm, t = native(); tx = t.Var('tx', 'int32'); a = t.decl_buffer((128,), 'float32', scope='shared')
    thread = t.IterVar(tvm.ir.Range(0, 128), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    stmt = t.AttrStmt(thread, 'thread_extent', 128,
        t.AttrStmt(t.IntImm('int32', 0), WS_SCOPE_ATTRIBUTE, 1,
            t.IfThenElse(tx < 64, t.BufferStore(a, t.FloatImm('float32', 1), [tx]),
                         t.Evaluate(a[tx]))))
    result, report = run(stmt)
    assert result.root.kind == 'sequence'  # physical thread binding is not a serial loop
    assert not report['summary']['diagnostic_codes']
    assert report['ws_scopes'][0]['status'] == 'complete'
    assert report['ws_scopes'][0]['backend_readiness'] == 'pending_ws_solver'
    assert all(o.issuer is not None for o in result.operations)
    assert not any(n.kind == 'pipeline_loop' for n in tree(result.root))
    assert report['ws_groups']


@needs_tilelang
def test_resolved_branch_exclusions_and_report_detachment():
    _, t = native(); a = t.decl_buffer((1,), 'float32')
    result, report = run(t.IfThenElse(t.IntImm('bool', 1),
        t.BufferStore(a, t.FloatImm('float32', 1), [0]), t.Evaluate(a[0])))
    assert report['excluded_sources']
    assert not any(n.kind == 'deferred_region' for n in tree(result.root))
    report['operations'].clear()
    assert execution_structure_report(result)['operations']


def test_entry_failure_and_bundle_still_name_new_stage(tmp_path):
    from tilesight_for_tilelang.api import profile_request
    from tilesight_for_tilelang.entry import KernelRequest
    from tilesight_for_tilelang.report import write_bundle
    profile = profile_request(KernelRequest('/missing/kernel.py', 'kernel'), stop_after='execution-structure')
    payload = profile.payload()
    assert payload['passes']['entry']['execution_status'] == 'failed'
    assert payload['passes']['execution-structure']['execution_status'] == 'not_run'
    assert payload['passes']['pipeline-analysis']['execution_status'] == 'not_run'
    bundle = write_bundle(profile, tmp_path)
    assert 'markdown' in bundle and 'perfetto' not in bundle
    assert 'P1 structural normalization' in bundle['markdown'].read_text()


@needs_tilelang
def test_public_entry_does_not_call_any_dependency_workload_or_backend(monkeypatch, tmp_path):
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.capture import Capture, DeviceFacts
    from tilesight_for_tilelang.semantics import dependency_pass, workload
    from tilesight_for_tilelang.report import write_bundle
    _, t = native(); a = t.decl_buffer((1,), 'float32'); prim = t.PrimFunc([], t.Evaluate(a[0]))
    monkeypatch.setattr(api, 'capture', lambda *a, **k: Capture(prim, DeviceFacts('test', (1,1,1), (128,1,1), 0, ()), 'sm_90a', (), ()))
    def forbidden(*a, **k):
        raise AssertionError('P1 ran a downstream stage')
    monkeypatch.setattr(api, 'translate', forbidden)
    monkeypatch.setattr(api.backend, 'load', forbidden)
    monkeypatch.setattr(dependency_pass, 'analyze_dependencies', forbidden)
    monkeypatch.setattr(workload, 'extract_operation_work', forbidden)
    result = api.profile_primfunc(prim, stop_after='execution-structure')
    assert result.status == 'complete'
    assert result.payload()['execution_structure']['summary']['execution_status'] == 'completed'
    assert result.estimate is None
    assert 'markdown' in write_bundle(result, tmp_path)


def test_scan_summary_distinguishes_execution_from_semantic_gaps():
    from tools.tileops_cases.run import coverage_summary
    rows = [dict(status='complete', passes={'execution-structure': {'execution_status': 'completed'}},
                 execution_structure={'coverage_status': value, 'diagnostic_codes': {}})
            for value in ('complete', 'limited')]
    rows.append(dict(status='refused', passes={'capture': {'execution_status': 'failed'}}))
    summary = coverage_summary(rows, 'execution-structure')
    assert summary['outcomes'] == {'execution_structure_complete': 1, 'execution_structure_limited': 1,
                                  'entry_or_capture_failed': 1}


@needs_tilelang
@pytest.mark.parametrize('mode,n,count,weight', [('cap16', 16, 16, (1,1)), ('cap16',17,16,(17,16)), ('full',17,17,(1,1)), ('cap16',0,0,(1,1))])
def test_mode_weights_identity_and_zero_trip(mode,n,count,weight):
    _, t = native(); k,j=t.Var('k','int32'),t.Var('j','int32');a=t.decl_buffer((64,),'float32')
    stmt=t.For(k,0,8,t.ForKind.SERIAL,t.For(j,2,n,t.ForKind.SERIAL,t.BufferStore(a,t.FloatImm('float32',1),[j])),annotations={'tl_pipelined_num_stages':2})
    result,report=run(stmt,mode)
    assert len(result.instances)==count
    assert all(i.cost_weight==weight for i in result.instances)
    assert len({i.instance_id for i in result.instances})==count
    assert all(i.bindings[0].actual_value is None for i in result.instances) if count<n else True
    assert report['policy']['inner_loop_mode']==mode
    assert len(result.operations)==(1 if n else 0)  # selected structure already excludes zero-trip body


@needs_tilelang
def test_nested_weights_do_not_leak_to_siblings():
    _,t=native();k,j,h=[t.Var(n,'int32') for n in ('k','j','h')];a=t.decl_buffer((1,),'float32')
    write=lambda v:t.BufferStore(a,t.FloatImm('float32',v),[0])
    body=t.SeqStmt([write(1),t.For(h,0,32,t.ForKind.SERIAL,write(2)),write(3)])
    result,_=run(t.For(k,0,8,t.ForKind.SERIAL,t.For(j,0,32,t.ForKind.SERIAL,body),annotations={'tl_pipelined_num_stages':2}))
    from collections import Counter
    assert Counter(i.cost_weight for i in result.instances)=={(2,1):32,(4,1):256}
    assert len({i.instance_id for i in result.instances})==288


@needs_tilelang
@pytest.mark.parametrize('n',[3,32])
def test_inner_header_uses_exact_ancestor_not_representative(n):
    _,t=native();k,j,h=[t.Var(n,'int32') for n in ('k','j','h')];a=t.decl_buffer((1,),'float32')
    inner=t.For(h,0,j+1,t.ForKind.SERIAL,t.BufferStore(a,t.FloatImm('float32',1),[0]))
    result,report=run(t.For(k,0,8,t.ForKind.SERIAL,t.For(j,0,n,t.ForKind.SERIAL,inner),annotations={'tl_pipelined_num_stages':2}))
    from fractions import Fraction
    assert 'inner_serial_header_unresolved' not in report['summary']['diagnostic_codes']
    assert sum(Fraction(*i.cost_weight) for i in result.instances)==n*(n+1)//2
    if n==3: assert len(result.instances)==6
    else: assert all(i.bindings[0].actual_value is None for i in result.instances)


def test_policy_is_not_silently_accepted_by_other_stages():
    from tilesight_for_tilelang.api import profile_request
    from tilesight_for_tilelang.entry import KernelRequest
    for stage in (None,'structure','workload','dependency'):
        with pytest.raises(ValueError,match='requires'):
            profile_request(KernelRequest('/missing/kernel.py','kernel'),stop_after=stage,pipeline_inner_loop_mode='full')


@needs_tilelang
def test_sibling_pipelines_keep_storage_and_scope_with_segments():
    _,t=native(); a=t.decl_buffer((3,),'float32',scope='shared')
    def loop(count):
        k=t.Var('k','int32')
        body=t.IfThenElse(k<2,t.BufferStore(a,t.FloatImm('float32',1),[k%3]),
                          t.BufferStore(a,t.FloatImm('float32',2),[k%3]))
        return t.For(k,0,count,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2})
    result,report=run(t.SeqStmt([loop(5),t.Evaluate(a[0]),loop(7)]))
    assert [n.kind for _,n in result.root.children]==['pipeline_segments','operation','pipeline_segments']
    assert len(result.pipeline_scopes)==4
    assert len({p.node_id for p in result.pipeline_scopes})==4
    assert len({i.instance_id for i in result.instances})==len(result.instances)
    assert not report['diagnostics']
    assert len({a['storage_ref'] for op in report['operations'] for a in op['accesses']})==1
    assert result.slot_regions and all(f.slot_count==3 for f in result.slot_regions)
    assert all(p['plan'].boundary_policy=='sequential_segments_no_cross_segment_overlap' for p in result.segments)


@needs_tilelang
def test_pipeline_dependent_inner_counts_average_per_operation_only():
    from fractions import Fraction
    _,t=native();k,j=t.Var('k','int32'),t.Var('j','int32');a=t.decl_buffer((8,),'float32')
    put=lambda n:t.BufferStore(a,t.FloatImm('float32',n),[0])
    body=t.SeqStmt([put(1),t.For(j,0,k+1,t.ForKind.SERIAL,put(2)),put(3)])
    stmt=t.For(k,0,8,t.ForKind.SERIAL,body,annotations={'tl_pipelined_num_stages':2})
    result,report=run(stmt)
    assert not report['diagnostics']
    by_source={o.operation_id:[] for o in result.operations}
    for instance in result.instances: by_source[instance.source_operation_id].append(instance)
    assert [sum(Fraction(*i.cost_weight) for i in group) for group in by_source.values()]==[1,Fraction(9,2),1]
    plan=[p['plan'] for p in result.multiplicity_plans if p['plan'].nonuniform][0]
    assert (plan.minimum_occurrences,plan.maximum_occurrences)==(1,8)
    assert len(plan.domains)==1 and plan.domains[0].variable.same_as(j)
    assert all(i.bindings[0].actual_value is None for i in result.instances if i.bindings)
    _,full=run(stmt,'full')
    assert 'inner_serial_header_unresolved' in full['summary']['diagnostic_codes']


@needs_tilelang
def test_resolved_symbolic_pipeline_header_is_parameter_not_error():
    from dataclasses import replace
    _,t=native(); k,n=t.Var('k','int32'),t.Var('n','int32');a=t.decl_buffer((1,),'float32')
    selected=select_branches(analyze_structure(t.For(k,0,8,t.ForKind.SERIAL,
        t.BufferStore(a,t.FloatImm('float32',1),[0]),annotations={'tl_pipelined_num_stages':2})))
    root=selected.normalized_root
    root=replace(root,loop=replace(root.loop,extent=replace(root.loop.extent,value=n,status='symbolic')))
    result=normalize_execution_structure(replace(selected,normalized_root=root))
    assert result.parameter_domains
    assert 'symbolic_loop_header' not in {d.code for d in result.diagnostics}


@needs_tilelang
def test_unresolved_structural_guard_is_not_an_exact_average():
    from dataclasses import replace
    _,t=native();k=t.Var('k','int32');a=t.decl_buffer((2,),'float32')
    stmt=t.For(k,0,8,t.ForKind.SERIAL,t.IfThenElse(k%2==0,
        t.BufferStore(a,t.FloatImm('float32',1),[0]),
        t.BufferStore(a,t.FloatImm('float32',2),[1])),annotations={'tl_pipelined_num_stages':2})
    selected=select_branches(analyze_structure(stmt))
    def obscure(n):
        n=replace(n,children=tuple((r,obscure(c)) for r,c in n.children))
        if n.execution_condition:
            n=replace(n,execution_condition=replace(n.execution_condition,
                condition=replace(n.execution_condition.condition,value=None,status='unresolved')))
        return n
    result=normalize_execution_structure(replace(selected,normalized_root=obscure(selected.normalized_root)))
    stores={o.operation_id for o in result.operations if o.site.kind=='store'}
    plans=[p['plan'] for p in result.multiplicity_plans if p['source_operation_id'] in stores]
    assert len(plans)==2
    assert all(p.mean_occurrences is None and p.status=='unresolved' for p in plans)
