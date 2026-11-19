"""S6.4 finite/core cuts preserve paired occurrences, not just total counts."""
from copy import deepcopy
import random
from types import SimpleNamespace
from conftest import needs_tilelang

from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.ws.projection import analyze, clip, split_relation, steady_interval


def partitions(span, lo, hi):
    end = span['first'] + span['step'] * span['count']
    return tuple(dict(part=label, coordinates=p)
        for label, a, b in (('prefix', span['first'], lo), ('core', lo, hi), ('suffix', hi, end))
        if (p := clip(span, a, b)))


def expand_pairs(row):
    a, b = row['source_coordinates'], row['target_coordinates']
    return [(a['first'] + i*a['step'], b['first'] + i*b['step']) for i in range(a['count'])]


def test_steady_interval_unions_slots_and_preserves_startup_cross_round_edge():
    n=128
    def view(source,first,step,count):
        return dict(source_event_ref=source,loop_ref='k',actor_cells=(0,),
                    coordinates=dict(first=first,step=step,count=count))
    views={f'slot{i}':view('submit',i,4,n//4) for i in range(4)}
    views['wait']=view('wait',1,1,n-1)
    views['init']=view('init',0,1,1)
    core=steady_interval(views,('k',),0,n)
    assert core==dict(lower=1,upper=n)
    row=dict(source_coordinates=dict(first=0,step=1,count=n-1),
             target_coordinates=dict(first=1,step=1,count=n-1))
    pieces=split_relation(row,partitions(dict(first=0,step=1,count=n),1,n),
                          partitions(dict(first=1,step=1,count=n-1),1,n))
    assert [p for r in pieces for p in expand_pairs(r)]==[(k,k+1) for k in range(n-1)]
    assert pieces[0]['source_partition']=='prefix' and pieces[0]['target_partition']=='core'
    assert pieces[1]['source_partition']==pieces[1]['target_partition']=='core'
    assert steady_interval({k:v for k,v in views.items() if k.startswith('slot')},('k',),0,n)==dict(lower=0,upper=n)


def test_pair_partition_is_exact_for_residues_broadcast_and_signed_offsets():
    rng = random.Random(824)
    for _ in range(400):
        n = rng.randrange(1, 45)
        a = dict(first=rng.randrange(-20, 20), step=rng.randrange(0, 6), count=n)
        b = dict(first=rng.randrange(-20, 20), step=rng.randrange(0, 6), count=n)
        def original(d):
            return d if d['step'] else dict(first=d['first'], step=1, count=1)
        left = partitions(original(a), -3, 14)
        right = partitions(original(b), 1, 18)
        row = dict(source_coordinates=a, target_coordinates=b)
        pieces = split_relation(row, left, right)
        assert [p for piece in pieces for p in expand_pairs(piece)] == expand_pairs(row)
        assert len(pieces) <= 5


def fixture():
    def view(loop, first, count, cell, order):
        return dict(loop_ref=loop, coordinates=dict(first=first, step=1, count=count),
                    actor_cells=(cell,), order=(order,))
    views = dict(init=view(None, 0, 1, 1, 0), produce=view('p', 0, 8, 0, 1),
                 consume=view('c', 1, 7, 1, 1), drain=view(None, 0, 1, 1, 2))
    for ref,v in views.items():v['source_event_ref']=ref
    def relation(a, b, first_a, first_b, step_a, step_b, n):
        return dict(source_domain_ref=a, target_domain_ref=b, source_event='done', target_event='start',
            source_loop_ref=views[a]['loop_ref'], target_loop_ref=views[b]['loop_ref'],
            source_coordinates=dict(first=first_a, step=step_a, count=n),
            target_coordinates=dict(first=first_b, step=step_b, count=n))
    rows = (relation('init', 'consume', 0, 1, 0, 1, 7),
            relation('produce', 'consume', 0, 1, 1, 1, 7),
            relation('consume', 'produce', 1, 0, 1, 1, 7),
            relation('produce', 'drain', 0, 0, 1, 0, 8))
    graph = dict(domains=views, relations=rows,
        actor_cells=(dict(domain_refs=('produce',)), dict(domain_refs=('init','consume','drain'))))
    loops = {ref: dict(axis=dict(lower=Fact.known(lo), extent=Fact.known(n), step=1))
             for ref,lo,n in (('p',0,8),('c',1,7))}
    selection=dict(candidate_loop_refs=('p','c'),auxiliary_loop_refs=(),requirements=(),
                   components=(dict(loop_refs=('p','c')),))
    return SimpleNamespace(graph_analysis=graph, loops=loops, source_node_ref='ws',loop_selection=selection)


def test_skip_first_round_and_drain_stay_finite_without_rewriting_sources():
    prepared = fixture(); before = deepcopy(prepared)
    result = analyze(prepared)
    assert prepared == before
    assert not result['requirements']
    assert result['candidate_core'] == dict(lower=1, upper=8)
    assert [(p['part'],p['coordinates']['count']) for p in result['domains']['produce']] == [('prefix',1),('core',7)]
    assert result['domains']['init'][0]['part'] == 'prefix'
    assert result['domains']['drain'][0]['part'] == 'suffix'
    for index, original in enumerate(prepared.graph_analysis['relations']):
        projected = [r for r in result['relations'] if r['relation_ref'] == index]
        assert [p for r in projected for p in expand_pairs(r)] == expand_pairs(original)
        if index in (0,3):
            assert all(r['scope'] == 'finite_boundary' for r in projected)
    # A source-role offset is not a certified common-axis scheduling distance.
    assert all('distance' not in r for r in result['relations'])
    assert result['pending'] and not result['main_loop_expansion']


def test_successive_loops_are_not_mistaken_for_concurrent_roles():
    prepared = fixture()
    prepared.graph_analysis['actor_cells'] = (dict(domain_refs=('produce','consume')),)
    result = analyze(prepared)
    assert result['candidate_core'] is None
    assert {r['code'] for r in result['requirements']} == {'ws_projection_multiple_actor_sections'}
    assert all(p['part'] == 'unclassified' for parts in result['domains'].values() for p in parts)


def test_large_loop_partition_size_is_constant():
    prepared = fixture(); n = 10**12
    for ref in ('p','c'):
        prepared.loops[ref]['axis']['extent'] = Fact.known(n - (ref == 'c'))
    for ref in ('produce','consume'):
        prepared.graph_analysis['domains'][ref]['coordinates']['count'] = n - (ref == 'consume')
    prepared.graph_analysis['relations'] = ()
    result = analyze(prepared)
    assert not result['requirements']
    assert sum(len(parts) for parts in result['domains'].values()) == 5


def test_finite_only_actor_does_not_require_a_fake_main_loop():
    prepared = fixture(); graph = prepared.graph_analysis
    graph['domains']['idle'] = dict(loop_ref=None, coordinates=dict(first=0,step=1,count=1),
                                   actor_cells=(2,),order=(0,))
    graph['actor_cells'] += (dict(domain_refs=('idle',)),)
    result = analyze(prepared)
    assert not result['requirements']
    part = result['domains']['idle'][0]
    assert part['part'] == 'prefix' and part['placement_basis'] == 'independent_finite_strand_serial_prefix'
    # A genuine core dependency takes precedence over the serial placement
    # convention, even though the receiver itself has no temporal section.
    graph['relations'] += (dict(source_domain_ref='produce',target_domain_ref='idle',
        source_loop_ref='p',target_loop_ref=None,source_event='done',target_event='start',
        source_coordinates=dict(first=7,step=1,count=1),
        target_coordinates=dict(first=0,step=0,count=1)),)
    result = analyze(prepared)
    assert not result['requirements']
    assert result['domains']['idle'][0]['part'] == 'suffix'
    graph['relations'] += (dict(source_domain_ref='idle',target_domain_ref='consume',
        source_loop_ref=None,target_loop_ref='c',source_event='done',target_event='start',
        source_coordinates=dict(first=0,step=0,count=1),
        target_coordinates=dict(first=1,step=1,count=1)),)
    result = analyze(prepared)
    assert result['domains']['idle'][0]['part'] == 'unclassified'
    assert any(r['code'] == 'ws_projection_finite_placement_unresolved' for r in result['requirements'])


@needs_tilelang
def test_common_pipeline_contract_preserves_signed_distances_only_for_loops():
    from dataclasses import replace
    from test_frontend_s3 import api
    from test_frontend_s5 import bind
    from tilesight_for_tilelang.frontend.dependency import analyze_dependencies
    from tilesight_for_tilelang.frontend.pipeline import validate
    _, t = api(); k = t.Var('k','int32')
    a = t.decl_buffer((1,), 'int32', name='a', scope='local')
    m = analyze_dependencies(bind(t.For(k,0,4,t.ForKind.SERIAL,t.BufferStore(a,a[0]+1,[0]))))
    region = next(r for r in m.dependency_plan.regions.values() if r.kind == 'pipeline')
    edge = region.constraints[0]
    region.constraints = (replace(edge,distance=-1),)
    assert not validate(m)
    region.kind = 'segment'
    assert (region.region_id,'dependency_distance_invalid') in validate(m)
    region.kind = 'pipeline'
    region.constraints = (replace(edge,distance=1.5),)
    assert (region.region_id,'dependency_distance_invalid') in validate(m)
