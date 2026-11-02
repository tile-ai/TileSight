from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_output import assemble_pipeline_output
"""B consumes A ownership and carries same-execution dependencies across groups."""
from dataclasses import replace
from types import SimpleNamespace as NS
import pytest
from conftest import needs_tilelang
from test_region_layout import node, analysis
from test_region_composition import domain, effect
from tilesight_for_tilelang.semantics.scheduling_plan.composition import reduce_regions
from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains import analyze_chains, chain_analysis_report
from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains.contracts import Endpoint
from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains.projection import ProjectedOperation, ChainProjection
from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains.state import MemoryUse
from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains.protocols import ProtocolEvent, analyze_protocols


def op(identity, *, reads=(), writes=(), participants=None, name='add', kind='binary', path=('value',), args=()):
    site = NS(name=name, kind=kind, source=identity, guards=(), expression_path=path,
        expression=NS(args=args, annotations={}), accesses=(), use_id=None)
    source = NS(operation_id=identity, site=site, issuer=None)
    instance = NS(instance_id=identity, source_operation_id=identity, bindings=(), cost_weight=(1,1), aggregation_ref=None)
    def use(e): return MemoryUse(e.region, identity + ':' + e.mode)
    return ProjectedOperation(Endpoint(instance, source), participants or domain(),
                              tuple(map(use, reads)), tuple(map(use, writes)))


def solve(root, operations, loops=()):
    p2 = analysis(root, loops)
    execution = replace(p2.execution, selected=NS(queries=None), operations=tuple(i.endpoint.operation for i in operations))
    layout = reduce_regions(assemble_pipeline_output(replace(p2, execution=execution)))
    return analyze_chains(layout, projection=ChainProjection(tuple(operations), None, ()))


def pairs(result, kind=None):
    return {(e.source,e.target) for e in result.dependencies if kind is None or any(r[0]==kind for r in e.reasons)}


def test_partial_write_and_participant_group_keep_prior_writer():
    group = node('g','participant_group',(('then',node('update',ops=('u',))),('else',node('empty'))))
    root=node('root','sequence',(('0',node('initial',ops=('w',))),('1',group),('2',node('read',ops=('r',)))))
    result=solve(root,[op('w',writes=(effect('w','write'),)),
        op('u',writes=(effect('u','write',size=4),),participants=domain(0,16)),op('r',reads=(effect('r','read'),))])
    assert {('w','r'),('u','r')} <= pairs(result,'RAW')
    assert not any('participant_branch_effect' in str(d) for d in result.diagnostics)
    assert all(e.distance==0 and e.source!=e.target for e in result.dependencies)


def test_loop_boundary_drains_and_preserves_anchor_without_traversing_p2():
    loop=node('k','serial_loop',(('body',node('opaque',ops=('inside',))),),('header',))
    root=node('root','sequence',(('0',node('w',ops=('w',))),('1',loop),('2',node('r',ops=('r',)))))
    result=solve(root,[op('w',writes=(effect('w','write'),)),op('header'),op('r',reads=(effect('r','read'),))],(loop,))
    boundary=next(iter(result.boundaries))
    assert {('w',boundary),('header',boundary),(boundary,'r')} <= pairs(result)
    assert ('w','r') not in pairs(result) and 'inside' not in result.consumed_instances
    assert set(result.consumed_instances)=={'w','header','r'}


def test_consecutive_and_zero_trip_loop_separators_keep_done_order():
    loops=tuple(node('k'+str(i),'serial_loop') for i in range(2))
    result=solve(node('root','sequence',tuple((str(i),n) for i,n in enumerate(loops))),[],loops)
    a,b=result.boundaries
    assert (a,b) in pairs(result)
    assert all('zero-trip' in v.assumption for v in result.boundaries.values())


def test_group_loop_prefix_inherits_parent_and_suffix_reaches_parent_read():
    loops=tuple(node('k'+str(i),'serial_loop') for i in range(2))
    variants=tuple(node('v'+str(i),'sequence',(('0',node('p'+str(i),ops=('p'+str(i),))),
        ('1',loop),('2',node('s'+str(i),ops=('s'+str(i),))))) for i,loop in enumerate(loops))
    g=node('g','participant_group',tuple(('then',v) for v in variants))
    root=node('root','sequence',(('0',node('w',ops=('w',))),('1',g),('2',node('r',ops=('r',)))))
    ops=[op('w',writes=(effect('w','write'),)),op('r',reads=(effect('r','read'),))]
    for i in range(2):
        ops += [op('p'+str(i),reads=(effect('p'+str(i),'read'),),participants=domain(i*16,(i+1)*16)),
                op('s'+str(i),writes=(effect('s'+str(i),'write'),),participants=domain(i*16,(i+1)*16))]
    result=solve(root,ops,loops)
    assert {('w','p0'),('w','p1'),('s0','r'),('s1','r')} <= pairs(result,'RAW')
    assert ('p0','p1') not in pairs(result) and ('s0','s1') not in pairs(result)
    assert len(result.groups)==1 and not next(iter(result.groups.values()))['hard_boundary']


def test_protocol_nonadjacent_wait_and_no_cross_round():
    def e(name,kind='ordinary',args=(),implicit=False):
        return ProtocolEvent(name,name,domain(),args,kind,implicit,ordinary_supported=kind=='ordinary')
    events=(e('copy','submit',implicit=True),e('arithmetic'),e('wait','wait',(0,)))
    r=analyze_protocols(events)
    assert ('copy','wait') in {(x.source,x.target) for x in r.relations}
    assert all(x.distance==0 for x in r.relations)
    assert analyze_protocols((e('wait','wait',(0,)),)).diagnostics
    assert not analyze_protocols((e('wait','wait',(0,)),),entry_state='drained_by_P3_boundary').diagnostics
    pending=(e('copy','submit',implicit=True),)
    assert analyze_protocols(pending).diagnostics
    assert not analyze_protocols(pending,closed=True).diagnostics


def test_named_barrier_completion_and_release():
    events=(ProtocolEvent('w','store',domain(),memory=True,ordinary_supported=True),
        ProtocolEvent('sync','tirx.tvm_storage_sync',domain(),(NS(value='shared'),3,32),'named_barrier'),
        ProtocolEvent('add','add',domain(),ordinary_supported=True))
    r=analyze_protocols(events)
    assert {('w','sync'),('sync','add')} <= {(e.source,e.target) for e in r.relations}
    assert not r.diagnostics


def test_participant_real_conflict_is_recorded_without_ordering_siblings():
    root=node('g','participant_group',(('then',node('w',ops=('w',))),('else',node('r',ops=('r',)))))
    result=solve(root,[op('w',writes=(effect('w','write'),),participants=domain(0,16)),
                       op('r',reads=(effect('r','read'),),participants=domain(16,32))])
    assert ('w','r','participant_effect_direction_unresolved') in result.diagnostics
    assert ('w','r') not in pairs(result) and ('r','w') not in pairs(result)


@pytest.mark.parametrize('kind',['guarded_group','participant_group'])
def test_condition_result_completes_before_controlled_child(kind):
    root=node('g',kind,(('then',node('work',ops=('w',))),('else',node('empty'))),('cond',))
    result=solve(root,[op('cond'),op('w')])
    assert ('cond','w') in pairs(result,'control_value')
    assert any(e.source=='cond' and e.target=='w' and e.source_event=='done' for e in result.dependencies)


def test_guard_context_survives_A_single_arm_reduction_before_loop():
    loop=node('k','serial_loop')
    arm=node('arm','sequence',(('0',node('commit',ops=('commit',))),('1',loop)))
    root=node('g','guarded_group',(('then',arm),('else',node('empty'))),('cond',))
    result=solve(root,[op('cond'),op('commit',name='tirx.ptx_commit_group',kind='call')],(loop,))
    assert ('cond','commit') in pairs(result,'control_value')
    assert ('commit','protocol_conditional_or_operand_order_unresolved') in result.diagnostics


def test_protocol_branch_join_is_not_a_serial_queue():
    root=node('g','participant_group',(('then',node('c',ops=('commit',))),('else',node('w',ops=('wait',)))))
    result=solve(root,[op('commit',name='tirx.ptx_commit_group',kind='call',participants=domain(0,16)),
        op('wait',name='tirx.ptx_wait_group',kind='call',args=(0,),participants=domain(16,32))])
    assert any(d[-1]=='async_external_entry_required' for d in result.diagnostics)
    assert ('commit','wait') not in pairs(result)


def test_parent_guard_stops_at_outer_loop_boundary():
    k=node('k','serial_loop')
    body=node('body','sequence',(('0',node('b',ops=('b',))),('1',k)))
    outer=node('j','serial_loop',(('body',body),))
    root=node('g','guarded_group',(('then',outer),('else',node('empty'))),('cond',))
    result=solve(root,[op('cond'),op('b')],(k,))
    assert ('cond','item:j') in pairs(result)
    assert ('cond','b') not in pairs(result) and ('cond','item:k') not in pairs(result)


@pytest.mark.parametrize('case',['same_chain','different_variant','outer_body'])
def test_scalar_classification_uses_domain_and_boundary_path(monkeypatch,case):
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.chains import analysis as module
    def scalar(execution,plan,operations,edges,inputs,diagnostics):
        edges.add('source','target',kind='scalar_value')
    monkeypatch.setattr(module,'_scalar_relations',scalar)
    loop=node('k','serial_loop')
    if case=='same_chain':
        root=node('root','sequence',(('0',node('s',ops=('source',))),('1',loop),('2',node('t',ops=('target',)))))
    elif case=='different_variant':
        root=node('g','participant_group',(('then',node('s',ops=('source',))),('else',node('t',ops=('target',)))))
    else:
        body=node('body','sequence',(('0',node('t',ops=('target',))),('1',loop)))
        outer=node('j','serial_loop',(('body',body),))
        root=node('root','sequence',(('0',node('s',ops=('source',))),('1',outer)))
    result=solve(root,[op('source'),op('target')],() if case=='different_variant' else (loop,))
    ref=next(r for r in result.scalar_references if r.get('source')=='source')
    if case=='same_chain':
        assert ref['status']=='covered_by_hard_boundary' and ref['boundaries']==('item:k',)
    else:
        assert ref['status']=='unresolved_structural_order'
    assert ('source','target') not in pairs(result,'scalar_value')


@needs_tilelang
def test_native_chain_entry_does_not_call_p2_solver_again(monkeypatch):
    from tilelang import tvm
    from test_pipeline_serial_selection import run
    from tilesight_for_tilelang.semantics.scheduling_plan import pipeline_relations, pipeline_analysis
    t=tvm.tirx; k=t.Var('k','int32');a=t.decl_buffer((8,),'float32',scope='shared')
    stmt=t.SeqStmt([t.BufferStore(a,1.,[0]),t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,a[0]+1,[0])),t.Evaluate(a[0])])
    _,p2,_=run(stmt);layout=reduce_regions(assemble_pipeline_output(p2))
    def fail(*a,**kw):raise AssertionError('B reopened P2 parser')
    monkeypatch.setattr(pipeline_relations,'analyze_same_round',fail)
    monkeypatch.setattr(pipeline_analysis,'analyze_pipeline_scopes',fail)
    result=analyze_chains(layout);report=chain_analysis_report(result)
    assert report['summary']['boundary_count']==1
    assert report['schema']=='tilesight-chain-analysis/v1'
    assert not result.diagnostics
