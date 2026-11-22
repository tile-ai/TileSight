"""Carrier-loop selection uses object coupling, before numerical domains."""
from copy import deepcopy
from types import SimpleNamespace
from conftest import needs_tilelang
from tilesight_for_tilelang.frontend.contracts import Fact
from tilesight_for_tilelang.frontend.dependency.ws.selection import group
from tilesight_for_tilelang.frontend.dependency.ws.projection import analyze


def action(event, loop, channel, slots, *, wait=False):
    return dict(event_ref=event,loop_ref=loop,loop_stack=(loop,) if loop else (),
                channel=channel,slot_bounds=slots,contributes=not wait,waits=wait)


def loops(*refs):
    return {r:dict(parent_loop_ref=None,empty=False,
                   axis=dict(lower=Fact.known(0),extent=Fact.known(8),step=1)) for r in refs}


def test_auxiliary_serial_loops_are_not_carrier_candidates():
    source=loops('p','c','compute','output')
    rows=(action('load','p',('mbarrier','bar'),(0,2)),
          action('wait','c',('mbarrier','bar'),(0,2),wait=True))
    before=deepcopy((rows,source))
    result=group(rows,source,lambda a,b:False,'ws')
    assert (rows,source)==before
    assert result['candidate_loop_refs']==('c','p')
    assert result['auxiliary_loop_refs']==('compute','output')
    assert not result['requirements']
    assert len(result['components'])==1


def test_shared_allocation_does_not_merge_disjoint_barrier_channels():
    rows=(action('p0','p',('mbarrier','bar'),(0,1)),
          action('c0','c',('mbarrier','bar'),(0,1),wait=True),
          action('q0','q',('mbarrier','bar'),(2,3)),
          action('d0','d',('mbarrier','bar'),(2,3),wait=True))
    result=group(rows,loops('p','c','q','d'),lambda a,b:False,'ws')
    assert {frozenset(c['loop_refs']) for c in result['components']}=={frozenset(('p','c')),frozenset(('q','d'))}
    assert len(result['couplings'])==2


def test_unknown_domain_does_not_select_known_preprocessing_loop_instead():
    source=loops('p','c','preprocess')
    source['p']['axis']['extent']=Fact.unresolved('dynamic_count')
    rows=(action('p0','p',('mbarrier','bar'),None),
          action('c0','c',('mbarrier','bar'),None,wait=True))
    selection=group(rows,source,lambda a,b:False,'ws')
    assert selection['candidate_loop_refs']==('c','p')
    assert selection['auxiliary_loop_refs']==('preprocess',)
    prepared=SimpleNamespace(source_node_ref='ws',loops=source,loop_selection=selection,
        graph_analysis=dict(domains={},relations=(),actor_cells=()))
    result=analyze(prepared)
    assert result['candidate_core'] is None
    assert result['main_loop_refs']==('c','p')
    assert [r['code'] for r in result['requirements']]==['ws_projection_axis_domain_unresolved']


def test_boundary_credit_and_same_actor_do_not_create_extra_role_axes():
    rows=(action('initial',None,('mbarrier','bar'),(0,0)),
          action('local','p',('mbarrier','bar'),(0,0)),
          action('wait','c',('mbarrier','bar'),(0,0),wait=True))
    result=group(rows,loops('p','c'),lambda a,b:True if a=='local' else False,'ws')
    assert not result['candidate_loop_refs']
    assert len(result['boundary_couplings'])==1
    assert result['unmatched_protocol_loop_refs']==('c','p')


def test_unknown_participants_remain_candidate_evidence_not_barrier_proof():
    rows=(action('p0','p',('named_barrier',3),(3,3)),
          action('c0','c',('named_barrier',3),(3,3),wait=True))
    result=group(rows,loops('p','c'),lambda a,b:None,'ws')
    assert result['candidate_loop_refs']==('c','p')
    assert result['couplings'][0]['actor_relation']=='unresolved'
    assert result['couplings'][0]['interpretation']=='candidate_object_coupling_not_generation_order'


def test_named_group_local_output_sync_is_auxiliary_not_a_missing_role():
    rows=(action('p','p',('mbarrier','bar'),(0,0)),
          action('c','c',('mbarrier','bar'),(0,0),wait=True),
          dict(action('sync0','out',('named_barrier',8),(8,8)),waits=True),
          dict(action('sync1','out',('named_barrier',8),(8,8)),waits=True))
    overlap=lambda a,b:a.startswith('sync') and b.startswith('sync')
    result=group(rows,loops('p','c','out'),overlap,'ws',actor_equivalent=overlap)
    assert result['candidate_loop_refs']==('c','p')
    assert result['auxiliary_loop_refs']==('out',)
    assert not result['requirements']
    assert result['local_rendezvous_loops'][0]['event_refs']==('sync0','sync1')


def test_unknown_or_merely_overlapping_actor_is_not_proved_local():
    rows=(dict(action('sync','out',('named_barrier',8),(8,8)),waits=True),)
    for equivalent in (None, lambda a,b:None, lambda a,b:False):
        result=group(rows,loops('out'),lambda a,b:True,'ws',actor_equivalent=equivalent)
        assert result['unmatched_protocol_loop_refs']==('out',)
        assert not result['auxiliary_loop_refs']


def test_other_actor_boundary_use_prevents_local_channel_classification():
    rows=(dict(action('sync','out',('named_barrier',8),(8,8)),waits=True),
          dict(action('boundary',None,('named_barrier',8),(8,8)),waits=True))
    result=group(rows,loops('out'),lambda a,b:a==b,'ws',actor_equivalent=lambda a,b:a==b)
    assert result['unmatched_protocol_loop_refs']==('out',)
    assert result['boundary_couplings'] and not result['local_rendezvous_loops']


def test_missing_arrival_partner_is_not_relabelled_as_local_sync():
    rows=(action('arrive','out',('named_barrier',8),(8,8)),)
    result=group(rows,loops('out'),lambda a,b:True,'ws',actor_equivalent=lambda a,b:True)
    assert result['unmatched_protocol_loop_refs']==('out',)
    assert not result['auxiliary_loop_refs']


def test_finite_submission_boundary_loop_is_not_a_periodic_role():
    rows=(action('submit','load',('mbarrier','q'),(0,0)),
          action('wait',None,('mbarrier','q'),(0,0),wait=True))
    result=group(rows,loops('load'),lambda a,b:False,'ws')
    assert result['auxiliary_loop_refs']==('load',)
    assert not result['candidate_loop_refs'] and not result['requirements']
    assert result['boundary_batch_loops'][0]['couplings']==result['boundary_couplings']
    for overlap in (True,None):
        assert group(rows,loops('load'),lambda a,b:overlap,'ws')['unmatched_protocol_loop_refs']==('load',)
    source=loops('load');source['load']['axis']['extent']=Fact.unresolved('unknown')
    assert group(rows,source,lambda a,b:False,'ws')['unmatched_protocol_loop_refs']==('load',)
    extra=action('unmatched','load',('mbarrier','other'),(0,0))
    assert group(rows+(extra,),loops('load'),lambda a,b:False,'ws')['unmatched_protocol_loop_refs']==('load',)


def test_auxiliary_loop_keeps_all_rounds_and_cross_boundary_pairs():
    from test_frontend_s6_ws_projection import fixture,expand_pairs
    prepared=fixture();graph=prepared.graph_analysis
    prepared.loops['output']=loops('output')['output']
    prepared.loops['output']['axis']['extent']=Fact.known(128)
    prepared.loop_selection['auxiliary_loop_refs']=('output',)
    graph['domains']['output']=dict(loop_ref='output',coordinates=dict(first=0,step=1,count=128),
        actor_cells=(1,),order=(3,))
    graph['actor_cells'][1]['domain_refs']+=('output',)
    relation=dict(source_domain_ref='consume',target_domain_ref='output',source_event='done',target_event='start',
        source_loop_ref='c',target_loop_ref='output',source_coordinates=dict(first=7,step=0,count=128),
        target_coordinates=dict(first=0,step=1,count=128))
    graph['relations']+=(relation,)
    result=analyze(prepared)
    assert not result['requirements']
    assert result['candidate_core']==dict(lower=1,upper=8)
    assert result['domains']['output'][0]['part']=='suffix'
    section=result['independent_sections'][0]
    assert section['loop_ref']=='output' and section['part']=='suffix' and section['representation']=='common_loop_selection'
    assert section['axis']['extent'].value==128 and not section['main_loop_expansion']
    rows=[r for r in result['relations'] if r['relation_ref']==len(graph['relations'])-1]
    assert all(r['scope']=='finite_boundary' for r in rows)
    assert [p for r in rows for p in expand_pairs(r)]==expand_pairs(relation)
    prepared.loops['output']['protocol_event_refs']=('submit',)
    solved=analyze(prepared)
    assert not solved['requirements']
    assert solved['independent_sections'][0]['representation']=='solved_finite_protocol'
    assert solved['domains']==result['domains'] and solved['relations']==result['relations']


@needs_tilelang
def test_real_ring_keeps_opposite_slot_phase_coupling():
    from test_frontend_s6_ws_memory import ring
    m,prepared,_=ring()
    selection=prepared.loop_selection
    assert len(selection['candidate_loop_refs'])==2 and len(selection['components'])==1
    assert not selection['requirements']
    assert not prepared.projection_analysis['requirements']
    # Ready and free channels both survive; opposing same-round phases do not
    # exclude matches in later rounds of the other source axis.
    assert len({tuple(e['source_slot_bounds']) for e in selection['couplings']})==2
