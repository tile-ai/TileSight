from types import SimpleNamespace
from copy import deepcopy
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.contracts import Event
from tilesight_for_tilelang.frontend.dependency.ws.output import export, families, constant_distance
from tilesight_for_tilelang.frontend.dependency.ws.projection import analyze


def fixture(n=8):
    views, events = {}, {}
    for name, source, first, cell in (('a0', 'a', 0, 0), ('a1', 'a', 1, 0), ('b0', 'b', 0, 1), ('b1', 'b', 1, 1)):
        views[name] = dict(source_event_ref=source, loop_ref=source, coordinates=dict(first=first,step=2,count=n//2),
                           actor_cells=(cell,), order=(cell, first), inner_iterations=())
        events[name] = Event(name, source, source, 'ctx', Fact.known({}), (), {}, ('work:'+source,))
    relations = []
    for i in (0, 1):
        relations.append(dict(source='a', target='b', source_domain_ref='a'+str(i), target_domain_ref='b'+str(i),
            source_loop_ref='a', target_loop_ref='b', source_event='done', target_event='start',
            source_coordinates=dict(first=i,step=2,count=n//2), target_coordinates=dict(first=i,step=2,count=n//2),
            reasons=('handoff',), assumptions=(), proofs=()))
    graph = dict(domains=views, events=events, relations=tuple(relations), boundary=dict(entry_domains=('entry',),exit_obligations=('exit',)),
                 requirements=[], actor_cells=(dict(domain_refs=('a0','a1')),dict(domain_refs=('b0','b1'))))
    loops = {r: dict(axis=dict(axis_id=r,lower=Fact.known(0),extent=Fact.known(n),step=1)) for r in ('a','b')}
    p = SimpleNamespace(source_node_ref='ws', graph_analysis=graph, loops=loops,
        loop_selection=dict(candidate_loop_refs=('a','b'), auxiliary_loop_refs=(), components=({},), requirements=()),
        protocol_analysis={}, queue_analysis={}, named_analysis={}, memory_analysis={})
    p.projection_analysis = analyze(p)
    return p


def test_slot_family_export_is_compact_preserves_ownership_and_endpoints():
    for n in (8, 1_000_000):
        p = fixture(n); before = deepcopy(p)
        regions, placement, pending = export(p)
        assert not pending and p == before
        r = next(iter(regions.values()))
        assert len(r.events) == 2 and len(r.constraints) == 1
        assert r.axis['extent'].value == n
        assert r.constraints[0].source_event == 'done' and r.constraints[0].distance == 0
        assert r.boundary['entry'] == ('entry',) and r.boundary['exit'] == ('exit',)
        assert sum(len(e.work_allocation['source_domains']) for e in r.events.values()) == 4
        assert {e.work_profile_refs for e in r.events.values()} == {('work:a',), ('work:b',)}


def test_finite_ws_boundaries_export_sequence_but_core_remains_periodic():
    p = fixture()
    for part in ('prefix', 'suffix'):
        p.graph_analysis['domains'][part] = dict(p.graph_analysis['domains']['a0'], loop_ref=None)
        p.graph_analysis['events'][part] = p.graph_analysis['events']['a0']
        p.projection_analysis['domains'][part] = (
            dict(part=part, coordinates=dict(first=0, step=1, count=1)),)
    regions, placement, pending = export(p)
    assert not pending
    pre, core, post = (regions[item['region_ref']] for item in placement['items'])
    assert pre.execution_mode == post.execution_mode == 'sequence'
    assert core.execution_mode == 'dependency_graph' and core.axis['extent'].value == 8


def test_finite_rounds_do_not_alias_a_legal_inter_iteration_dependency_to_a_cycle():
    p=fixture()
    span=dict(first=0,step=1,count=2)
    p.loops['pre']=dict(axis=dict(axis_id='pre',lower=Fact.known(0),extent=Fact.known(2),step=1))
    for order,ref in enumerate(('pa','pb')):
        p.graph_analysis['domains'][ref]=dict(source_event_ref=ref,loop_ref='pre',coordinates=span,
            actor_cells=(0,),order=(order,),inner_iterations=())
        p.graph_analysis['events'][ref]=Event(ref,ref,ref,'ctx',Fact.known({}),(),{},('work:'+ref,))
        p.projection_analysis['domains'][ref]=(dict(part='prefix',coordinates=span),)
    for a,b,left,right in [('pa','pb',span,span),
            ('pb','pa',dict(first=0,step=1,count=1),dict(first=1,step=1,count=1))]:
        index=len(p.graph_analysis['relations'])
        edge=dict(source=a,target=b,source_domain_ref=a,target_domain_ref=b,
            source_loop_ref='pre',target_loop_ref='pre',source_event='done',target_event='start',
            source_coordinates=left,target_coordinates=right,reasons=('issue_order',),assumptions=(),proofs=())
        p.graph_analysis['relations']+= (edge,)
        p.projection_analysis['relations']=(*p.projection_analysis['relations'],dict(edge,
            relation_ref=index,source_partition='prefix',target_partition='prefix',scope='finite_boundary'))
    # A protocol loop has already been solved together with its scope. Never
    # send it back to the isolated ordinary-loop parser to rediscover commits.
    p.projection_analysis['independent_sections']=(dict(loop_ref='pre',part='prefix',
        domain_refs=('pa','pb'),representation='solved_finite_protocol'),)
    regions,placement,pending=export(p)
    assert not pending,pending
    prefix=regions[placement['items'][0]['region_ref']]
    assert [e.operation_ref for e in prefix.events.values()]==['pa','pb','pa','pb']
    assert all(e.work_allocation['source_domains'][0]['coordinates']['count']==1
               for e in prefix.events.values())
    core=regions[placement['items'][1]['region_ref']]
    assert core.kind=='pipeline' and core.axis['extent'].value==8 and len(core.events)==2
    # Routing solved protocol sections must not bypass an unclosed scope.
    p.queue_analysis={'requirements':[dict(code='ws_queue_wait_unmatched',owner='pa')]}
    rejected,_,pending=export(p)
    assert not rejected and pending[0]['code']=='ws_queue_wait_unmatched'


def test_finite_pair_projection_preserves_broadcast_and_does_not_expand_core():
    from tilesight_for_tilelang.frontend.dependency.ws.output_finite import relation_pieces
    edge=dict(source_domain_ref='core',target_domain_ref='tail',
        source_partition='core',target_partition='suffix',
        source_coordinates=dict(first=0,step=1,count=1000000),
        target_coordinates=dict(first=0,step=0,count=1000000))
    assert list(relation_pieces([edge],{('tail','suffix')}))==[edge]
    reverse=dict(edge,source_partition='prefix',target_partition='core',
        source_coordinates=dict(first=0,step=1,count=2),
        target_coordinates=dict(first=3,step=0,count=2),pair_ranks=(7,9))
    pieces=list(relation_pieces([reverse],{('core','prefix')}))
    assert [p['source_coordinates']['first'] for p in pieces]==[0,1]
    assert [p['target_coordinates']['first'] for p in pieces]==[3,3]
    assert [p['pair_ranks'] for p in pieces]==[(7,8),(8,9)]


def test_overlapping_variants_are_not_cost_conserving_aliases():
    p = fixture(); views = p.graph_analysis['domains']
    p.projection_analysis['domains']['a1'] = p.projection_analysis['domains']['a0']
    groups, pending = families(views, p.projection_analysis['domains'], lower=0, upper=8)
    assert pending and pending[0]['code'] == 'ws_output_template_domain_unresolved'


def test_signed_coordinate_distance_and_broadcast_are_not_conflated():
    assert constant_distance(dict(first=3,step=2,count=4),dict(first=1,step=2,count=4)) == -2
    assert constant_distance(dict(first=0,step=0,count=4),dict(first=0,step=1,count=4)) is None


def test_named_arrival_does_not_alias_release_or_acquire_work():
    p = fixture()
    v = p.graph_analysis['domains']['a0']
    p.graph_analysis['domains']['a0'] = dict(v,internal_kind='named_barrier_arrival')
    _, _, pending = export(p)
    assert any(r['code'] == 'ws_output_template_domain_unresolved' for r in pending)


def test_alternating_directions_do_not_become_a_same_round_cycle():
    p = fixture()
    a, b = p.graph_analysis['relations']
    b = dict(b, source='b', target='a', source_domain_ref='b1', target_domain_ref='a1',
             source_loop_ref='b', target_loop_ref='a')
    p.graph_analysis['relations'] = (a, b)
    p.projection_analysis = analyze(p)
    regions, _, pending = export(p)
    assert not regions
    assert any(r['code'] == 'ws_output_periodic_relation_coverage_unresolved' for r in pending)


def test_positive_cost_predicate_is_not_contracted_by_structural_heuristic():
    from tilesight_for_tilelang.frontend.dependency.ws.output_controls import project
    p=fixture();ops={};nodes={}
    for name in ('a0','a1'):
        p.graph_analysis['domains'][name]['inner_iterations']=({'axis_id':'j','loop_ref':'inner','representative_index':0},)
    ops['a']=SimpleNamespace(work=dict(disposition='quantified'),owner_node_ref='predicate',
        result_specs=({'result_id':'expr'},),semantics=dict(completion='immediate',effects=()))
    ops['b']=SimpleNamespace(work=dict(disposition='quantified'))
    nodes['predicate']=SimpleNamespace(kind='branch',expr_refs={'predicate':'expr'},attributes={
        'predicate_attribution':dict(value_axis_ids=('a','j'),complete=True)})
    m=SimpleNamespace(operations=ops,nodes=nodes)
    projected, ledger=project(m,p)
    assert projected is p and not ledger
    assert {e.work_profile_refs for e in projected.graph_analysis['events'].values()} == {('work:a',),('work:b',)}


def test_phase_variants_use_conservative_envelope_with_joint_coverage():
    p = fixture()
    a, b = p.graph_analysis['relations']
    p.graph_analysis['relations'] = (dict(a, source_event='start'), b)
    p.projection_analysis = analyze(p)
    regions, _, pending = export(p)
    assert not pending
    edge, = next(iter(regions.values())).constraints
    assert (edge.source_event, edge.target_event, edge.distance) == ('done', 'start', 0)
    assert 'conservative_event_envelope' in edge.assumptions


def test_contiguous_opposite_fragments_cannot_be_extrapolated_to_cycle():
    p = fixture()
    for name, view in p.graph_analysis['domains'].items():
        view['coordinates'] = dict(first=0 if name.endswith('0') else 4, step=1, count=4)
    a, b = p.graph_analysis['relations']
    p.graph_analysis['relations'] = (
        dict(a, source_coordinates=dict(first=0,step=1,count=4),target_coordinates=dict(first=0,step=1,count=4)),
        dict(b, source='b', target='a',source_domain_ref='b1',target_domain_ref='a1',
             source_loop_ref='b',target_loop_ref='a',
             source_coordinates=dict(first=4,step=1,count=4),target_coordinates=dict(first=4,step=1,count=4)))
    p.projection_analysis = analyze(p)
    regions, _, pending = export(p)
    assert not regions and any(r['code']=='ws_output_periodic_envelope_cycle' for r in pending)


def test_dense_transitive_path_covers_sparse_direct_edge_but_not_reverse_phase():
    from tilesight_for_tilelang.frontend.dependency.ws.output import implied_same_round
    edges = {('a','done','c','start',0),('c','done','b','start',0)}
    assert implied_same_round(('a','start','b','start',0), edges)
    assert not implied_same_round(('a','done','b','done',1), edges)
    assert not implied_same_round(('b','done','a','start',0), edges)
    assert not implied_same_round(('a','done','b','start',0), {('a','start','b','start',0)})


def test_persistent_residue_group_preserves_distinct_sources_and_pair_occurrences():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.ws.periodic_group import group
    for n in (8, 1000000):
        p = fixture(n)
        p.task_analysis = dict(averaging=dict(status='ready'))
        for name, view in p.graph_analysis['domains'].items():
            view['source_event_ref'] = name
            p.graph_analysis['events'][name] = replace(p.graph_analysis['events'][name], operation_ref=name)
        q = group(p)
        assert q.projection_analysis['candidate_core'] == dict(lower=0, upper=n//2)
        assert len(q.graph_analysis['domains']) == 4
        assert sum(r['source_coordinates']['count'] for r in q.graph_analysis['relations']) == n
        regions, _, pending = export(p)
        assert not pending
        core, = regions.values()
        assert len(core.events) == 4 and len(core.constraints) == 2
        assert {e.operation_ref for e in core.events.values()} == {'a0','a1','b0','b1'}
        assert all(e.distance == 0 for e in core.constraints)
        assert core.axis['extent'].value == n//2



def test_residue_group_keeps_adjacent_finite_tail_occurrences_distinct():
    from dataclasses import replace
    from tilesight_for_tilelang.frontend.dependency.ws.periodic_group import group
    p=fixture(10);p.task_analysis=dict(averaging=dict(status='ready'))
    p.projection_analysis['candidate_core']=dict(lower=1,upper=8)
    p.graph_analysis['domains']['control']=dict(p.graph_analysis['domains']['a0'],
        source_event_ref='control',coordinates=dict(first=0,step=1,count=10))
    p.graph_analysis['events']['control']=replace(p.graph_analysis['events']['a0'],
        event_id='control',operation_ref='control')
    p.projection_analysis['domains']['control']=(dict(part='core',coordinates=dict(first=0,step=1,count=10)),)
    edge=dict(p.graph_analysis['relations'][0],source_domain_ref='control',target_domain_ref='control',
        source_loop_ref='a',target_loop_ref='a',source_coordinates=dict(first=0,step=1,count=9),
        target_coordinates=dict(first=1,step=1,count=9))
    p.graph_analysis['relations']+=(edge,)
    q=group(p)
    tails=[(ref,parts[0]) for ref,parts in q.projection_analysis['domains'].items()
           if ref.startswith('control/') and parts[0]['part']=='suffix']
    assert [x['coordinates']['first'] for _,x in tails]==[7,8,9]
    assert all(x['coordinates']['count']==1 for _,x in tails)
    edges=[r for r in q.graph_analysis['relations'] if r['source_domain_ref'].startswith('control/')]
    assert sum(r['source_coordinates']['count'] for r in edges)==9
    assert all(r['source_domain_ref']!=r['target_domain_ref'] for r in edges)
