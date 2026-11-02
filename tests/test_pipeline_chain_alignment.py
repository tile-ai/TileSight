"""Reviewed execution contracts shared by independently implemented P2 and B."""
from dataclasses import replace
from types import SimpleNamespace as NS
import importlib
import pytest
from conftest import needs_tilelang
from test_chain_analysis import op, solve as solve_b
from test_region_layout import node, analysis
from test_region_composition import domain, effect


@pytest.fixture(params=['p2', 'b'])
def solver(request, monkeypatch):
    def run(root, ops):
        if request.param == 'b':
            result = solve_b(root, ops)
            return NS(edges=result.dependencies, diagnostics=result.diagnostics,
                      sync=result.synchronizations, findings=result.source_findings)
        from tilesight_for_tilelang.semantics.scheduling_plan import pipeline_relations as m
        from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_contracts import PipelineRelations
        monkeypatch.setattr(m, 'project_pipeline_accesses', lambda *a: NS(operations=ops, equal_symbols=()))
        execution = replace(analysis(root).execution, selected=NS(queries=None))
        result = m.analyze_same_round(execution, PipelineRelations(root))
        return NS(edges=result.relations, diagnostics=result.diagnostics,
                  sync=result.synchronizations, findings=result.source_findings)
    return run


def pairs(result, kind=None):
    return {(e.source, e.target) for e in result.edges
            if kind is None or any(r[0] == kind for r in e.reasons)}


@pytest.mark.parametrize('module', ['pipeline_relations', 'composition.chains.interpreter'])
@pytest.mark.parametrize('difference', ['occurrence', 'bindings'])
def test_expression_identity_keeps_copies_of_the_same_source(module, difference):
    items=[]
    for n in range(2):
        for suffix,path in [('load',('value','arg:0')), ('root',('value',))]:
            item=op(str(n)+suffix,path=path)
            item.endpoint.operation.site.source='shared-source'
            item.endpoint.operation.site.occurrence=(n,) if difference=='occurrence' else (0,)
            item.endpoint.instance.bindings=(n,) if difference=='bindings' else ()
            items.append(item)
    m=importlib.import_module('tilesight_for_tilelang.semantics.scheduling_plan.'+module)
    children,parents=m.expression_tree(items)
    assert parents=={'0load':'0root','1load':'1root'}
    assert set(children)=={'0load','0root','1load','1root'}


def test_condition_roots_do_not_mix_statements_or_control_siblings(solver):
    condition = node('condition', 'sequence', (('0', node('a', ops=('a',))),
        ('1', node('b', ops=('b',)))))
    group = node('g', 'participant_group', (('then', node('work', ops=('w',))),
        ('else', node('empty'))))
    wrapper = node('wrapper', 'sequence', (('condition', condition), ('domains', group)), syntax='if')
    root = node('root', 'sequence', (('0', wrapper), ('next', node('unrelated', ops=('u',)))))
    result = solver(root, [op(i) for i in ('a', 'b', 'w', 'u')])
    assert pairs(result, 'control_value') == {('a', 'w'), ('b', 'w')}
    assert all(e.source_event == 'done' for e in result.edges if ('control_value' in str(e.reasons)))


@pytest.mark.parametrize('kind', ['participant_group', 'guarded_group'])
@pytest.mark.parametrize('modes', [('write', 'read'), ('read', 'write'), ('write', 'write'), ('read', 'read')])
def test_only_concurrent_conflicting_branch_effects_are_diagnosed(solver, kind, modes):
    root = node('g', kind, (('then', node('a', ops=('a',))), ('else', node('b', ops=('b',)))))
    ops = [op(i, participants=domain(n*16, (n+1)*16),
              **{('reads' if mode == 'read' else 'writes'): (effect(i, mode),)})
           for n, (i, mode) in enumerate(zip(('a', 'b'), modes))]
    result = solver(root, ops)
    conflict = any(d[-1] == 'participant_effect_direction_unresolved' for d in result.diagnostics)
    assert conflict == (kind == 'participant_group' and 'write' in modes)
    assert not {('a', 'b'), ('b', 'a')} & pairs(result)


def test_inherited_partial_writer_is_not_a_sibling_operation(solver):
    group = node('g', 'participant_group', (('then', node('u', ops=('u',))), ('else', node('empty'))))
    root = node('root', 'sequence', (('0', node('w', ops=('w',))), ('1', group), ('2', node('r', ops=('r',)))))
    result = solver(root, [op('w', writes=(effect('w', 'write'),)),
        op('u', writes=(effect('u', 'write', size=4),), participants=domain(0,16)),
        op('r', reads=(effect('r', 'read'),))])
    assert not any(d[-1] == 'participant_effect_direction_unresolved' for d in result.diagnostics)
    assert {('w', 'r'), ('u', 'r')} <= pairs(result, 'RAW')


@pytest.mark.parametrize('name,args,action', [('tl.set_max_nreg', (128, 1), 'allocate'),
    ('tl.set_max_nreg', (24, 0), 'deallocate'), ('tl.no_set_max_nreg', (), 'noop')])
def test_register_control_preserves_data_edges_without_memory_rendezvous(solver, name, args, action):
    root = node('root', 'sequence', tuple((i, node(i, ops=(i,))) for i in ('w', 'reg', 'r')))
    result = solver(root, [op('w', writes=(effect('w','write'),)),
        op('reg', name=name, kind='call', args=args), op('r', reads=(effect('r','read'),))])
    record, = result.sync
    assert record['action'] == action
    assert record['status'] == ('noop' if action == 'noop' else 'recognized_unmodeled')
    assert ('w','r') in pairs(result,'RAW') and not pairs(result,'synchronization')
    assert not result.diagnostics
    assert bool(result.findings) == (action != 'noop')


def test_topk_exact_subdomain_barrier_with_empty_sibling(solver):
    arm = node('arm', 'sequence', (('0', node('w', ops=('w',))), ('1', node('bar', ops=('bar',)))))
    root = node('root', 'sequence', (('0', node('g', 'participant_group',
        (('then', arm), ('else', node('empty'))))), ('1', node('r', ops=('r',)))))
    result = solver(root, [op('w', kind='store', writes=(effect('w','write'),), participants=domain(0,16)),
        op('bar', name='tirx.tvm_storage_sync', kind='call', args=(NS(value='shared'),3,16), participants=domain(0,16)),
        op('r', reads=(effect('r','read'),))])
    assert not result.diagnostics
    assert {('w','bar'), ('bar','r')} <= pairs(result,'synchronization')


@pytest.fixture(params=['pipeline_protocols', 'composition.chains.protocols'])
def protocol(request):
    return importlib.import_module('tilesight_for_tilelang.semantics.scheduling_plan.' + request.param)


def test_same_queue_sibling_events_never_get_group_numbers(protocol):
    E = protocol.ProtocolEvent
    es = (E('copy','copy',domain(),kind='submit',implicit_commit=True,route=(('g',0),)),
          E('wait','wait',domain(),(0,),kind='wait',route=(('g',1),)))
    result = protocol.analyze_protocols(es)
    assert not result.relations
    assert all(d[-1]=='protocol_branch_order_unresolved' for d in result.diagnostics)
    if protocol.__name__.endswith('.pipeline_protocols'):
        cross = protocol.analyze_protocols(es,cross_round=True,invariant_endpoints=('copy','wait'),trip_count=8)
        assert not cross.relations and cross.diagnostics


def test_named_barrier_does_not_release_unordered_sibling(protocol):
    E = protocol.ProtocolEvent
    es = (E('bar','bar',domain(),(NS(value='shared'),3,32),'named_barrier',route=(('g',0),)),
          E('other','load',domain(),memory=True,ordinary_supported=True,route=(('g',1),)),
          E('suffix','load',domain(),memory=True,ordinary_supported=True))
    result = protocol.analyze_protocols(es)
    assert {(e.source,e.target) for e in result.relations} == {('bar','suffix')}
    if protocol.__name__.endswith('.pipeline_protocols'):
        result = protocol.analyze_protocols(es,cross_round=True,invariant_endpoints=('bar',),trip_count=8)
        assert not any('other' in (e.source,e.target) for e in result.relations)


def test_barrier_id_is_not_partitioned_by_branch_or_domain(protocol):
    E = protocol.ProtocolEvent
    es = tuple(E(str(n),'bar',domain(n*16,(n+1)*16),(NS(value='shared'),3,16),
                 'named_barrier',route=(('g',n),)) for n in range(2))
    result = protocol.analyze_protocols(es)
    assert not result.relations and len(result.diagnostics)==2


def test_disjoint_thread_queues_keep_their_own_waits(protocol):
    E=protocol.ProtocolEvent
    es=tuple(event for n in range(2) for event in (
        E('copy'+str(n),'copy',domain(n*16,(n+1)*16),kind='submit',implicit_commit=True,route=(('g',n),)),
        E('wait'+str(n),'wait',domain(n*16,(n+1)*16),(0,),kind='wait',route=(('g',n),))))
    result=protocol.analyze_protocols(es)
    assert not result.diagnostics
    assert {(e.source,e.target) for e in result.relations}=={('copy0','wait0'),('copy1','wait1')}


def test_common_prefix_copy_is_not_duplicated_by_protocol_join(solver):
    group=node('g','participant_group',(('then',node('wait',ops=('wait',))),
        ('else',node('other',ops=('other',)))))
    root=node('root','sequence',(('0',node('copy',ops=('copy',))),('1',group)))
    result=solver(root,[op('copy',name='tl.tileop.async_copy',kind='call',participants=domain(0,16)),
        op('wait',name='tirx.ptx_wait_group',kind='call',args=(0,),participants=domain(0,16)),
        op('other',participants=domain(16,32))])
    assert not result.diagnostics
    assert pairs(result,'async_completion')=={('copy','wait')}
    assert ('wait','other') not in pairs(result,'synchronization')


@needs_tilelang
@pytest.mark.parametrize('module', ['pipeline_calls', 'composition.chains.calls'])
@pytest.mark.parametrize('selector', [30, 1000000000, 'thread_pairs'])
def test_direct_shuffle_wraps_bounded_residues(module, selector):
    from test_pipeline_calls import prepare, native
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_relations import expression_tree
    tvm,t=native();a=t.decl_buffer((1,), 'float32', scope='local')
    def body(k,tx):
        index=tx//2*2 if selector=='thread_pairs' else selector
        call=t.call_intrin('float32',tvm.ir.Op.get('tl.shfl_sync'),t.IntImm('uint32',0xffffffff),a[0],index,2)
        return t.BufferStore(a,call,[0])
    p1,items=prepare(body,(a,))
    ops={i.endpoint.endpoint_id:i for i in items};children,_=expression_tree(items)
    item=next(i for i in items if i.endpoint.operation.site.name=='tl.shfl_sync')
    m=importlib.import_module('tilesight_for_tilelang.semantics.scheduling_plan.'+module)
    record=m.describe_collective(p1,item,ops,children)
    assert record['status']=='interpreted',record
    assert record['selector_residues']==((0,1) if selector=='thread_pairs' else (selector%2,))
    assert record['selector_residue_interpretation']=='conservative_interval_candidates'
