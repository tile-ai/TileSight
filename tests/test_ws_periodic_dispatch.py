"""Selector projection composes existing event domains, not source expressions."""
from dataclasses import replace
from types import SimpleNamespace as NS
from tilesight_for_tilelang.semantics.ws_projection.coordinates import CoordinateDomain,ProjectedRelation
from tilesight_for_tilelang.semantics.ws_projection.dispatch import eliminate_controls,selector_events
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.model_facts import Operation


def relation(a,b,x,y,source_event='done',target_event='start'):
    domain=lambda s:CoordinateDomain('k','logical','round',s)
    return ProjectedRelation(a+'->'+b,a,source_event,b,target_event,domain(x),domain(y),
                             'periodic',y.first-x.first,'source')


def test_composition_intersects_middle_coordinates_and_preserves_event_types():
    # Source k -> selector k+1 -> target k+3, only selector rounds 1 mod 3.
    left=relation('wait','selector',Series(0,1,8),Series(1,1,8))
    right=relation('selector','copy',Series(1,3,3),Series(3,3,3),'start')
    out,audit=eliminate_controls((left,right),('selector',))
    edge,=out
    assert (edge.source,edge.source_event,edge.target,edge.target_event,edge.distance)==('wait','done','copy','start',3)
    assert edge.source_domain.coordinates==Series(0,3,3)
    assert edge.target_domain.coordinates==Series(3,3,3)
    assert audit==( ('selector',1,1,1), )


def test_different_slot_residues_never_create_a_dependency():
    left=relation('a','selector',Series(0,3,40),Series(0,3,40))
    right=relation('selector','b',Series(1,3,40),Series(1,3,40),'start')
    assert eliminate_controls((left,right),('selector',))[0]==()


def test_protocol_control_contraction_preserves_open_flip_endpoint():
    left=relation('copy','arrive',Series(0,1,4),Series(0,1,4))
    right=replace(relation('arrive','flip',Series(0,1,4),Series(0,1,4)),
                  target_domain=None,kind='unresolved',distance=None,
                  issues=(('coordinate_axis_not_mapped','barrier:flip'),))
    out,audit=eliminate_controls((left,right),('arrive',))
    edge,=out
    assert (edge.source,edge.target)==('copy','flip')
    assert edge.source_domain.coordinates==Series(0,1,4)
    assert edge.target_domain is None and edge.kind=='boundary' and edge.distance is None
    assert audit==(('arrive',1,1,1),)


def test_selector_identity_excludes_numeric_comparisons_and_nested_value_branch():
    def node(identity,path,kind='sequence',children=(),ops=(),condition_kind=''):
        return NS(node_id=identity,occurrence=path,kind=kind,children=children,
                  operations=ops,condition_kind=condition_kind)
    numeric=node('numeric',(1,0,0),'guarded_group',ops=('value',),condition_kind='coordinate')
    head=node('head',(1,0),'guarded_group',children=(('then',numeric),),ops=('test',),condition_kind='coordinate')
    root=node('root',(),children=(('slot',node('slot',(1,),children=(('body',head),))),))
    events=tuple(NS(event_id=i,endpoint_ref=i) for i in ('test','value','other'))
    plan=NS(prepared=NS(root=root,handoff_endpoints=(NS(selector_loops=((1,),)),)),events=events)
    ops={i:Operation(i,i,'actor','scalar','cmp','bool') for i in ('test','value','other')}
    assert selector_events(plan,ops)==('test',)


def test_explicit_dependency_only_cost_policy_projects_sparse_bookkeeping_control():
    root=NS(node_id='root',occurrence=(),kind='sequence',children=(),operations=(),condition_kind='')
    events=(NS(event_id='bookkeeping',endpoint_ref='ordinary'),
            NS(event_id='protocol',endpoint_ref='ordinary-protocol'),
            NS(event_id='numeric',endpoint_ref='ordinary-numeric'))
    plan=NS(prepared=NS(root=root,handoff_endpoints=()),events=events)
    operations={
        'bookkeeping':Operation('bookkeeping','source','actor','scalar','mod','int32',
            attributes=(('cost_policy','dependency_only_integer_bookkeeping'),)),
        'protocol':Operation('protocol','source3','actor','control','barrier_arrive','float32'),
        'numeric':Operation('numeric','source2','actor','scalar','cmp','bool'),
    }
    assert selector_events(plan,operations)==('bookkeeping','protocol')


def test_dispatch_projection_does_not_enumerate_the_main_loop():
    n=10**12
    left=relation('a','condition',Series(0,1,n),Series(0,1,n))
    right=relation('condition','b',Series(0,1,n),Series(0,1,n),'start')
    edges,_=eliminate_controls((left,right),('condition',))
    assert len(edges)==1 and edges[0].source_domain.coordinates.count==n


def test_named_condition_head_consumes_selection_use_identity():
    def node(kind,path,children=(),ops=(),use=None):
        return NS(kind=kind,occurrence=path,children=children,operations=ops,
            condition_kind='coordinate',original=NS(syntax=NS(attribute=lambda key:use)))
    condition=node('evaluate',(1,0),ops=('test',),use='condition-use:7')
    domains=node('guarded_group',(1,1))
    sequence=node('sequence',(1,),children=(('condition',condition),('domains',domains)))
    plan=NS(prepared=NS(root=sequence,handoff_endpoints=(NS(selector_loops=((1,),)),)),
            events=(NS(event_id='event',endpoint_ref='test'),))
    ops={'event':Operation('event','source','actor','scalar','cmp','bool')}
    assert selector_events(plan,ops)==('event',)
    condition.original.syntax.attribute=lambda key:None
    assert selector_events(plan,ops)==()


def test_composed_provenance_keeps_both_sources_without_changing_edge_semantics():
    source = ('raw:0', 0, (('local_RAW', 'precise', 'source'),))
    target = ('issue:0', 0, (('launch', 'precise', 'target'),))
    left = relation('a', 'selector', Series(0, 1, 8), Series(1, 1, 8))
    right = relation('selector', 'b', Series(1, 3, 3), Series(3, 3, 3), 'start')
    plain, plain_audit = eliminate_controls((left, right), ('selector',))
    annotated, audit = eliminate_controls((replace(left, provenance=(source,)),
        replace(right, provenance=(source, target))), ('selector',))
    assert tuple(replace(r, provenance=()) for r in annotated) == plain
    assert audit == plain_audit
    assert annotated[0].provenance == (source, target)
    assert annotated[0].reason == 'selector_control_projection'
    assert replace(annotated[0], relation_ref='renamed').provenance == (source, target)
