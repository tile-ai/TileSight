from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def fixture(extent=None):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.scoped_context import snapshot_expressions
    from tilesight_for_tilelang.semantics.contracts import SourceRef
    t = tvm.tirx
    i, j, tx, bx, k = [t.Var(s, 'int32') for s in ('i','j','tx','bx','k')]
    def axis(v, kind, n, tag=None):
        return NS(variable=v, execution=kind, numeric_minimum=0,
                  numeric_extent=n if type(n) is int else None,
                  minimum=NS(value=t.IntImm('int32',0)), extent=NS(value=n),
                  source=SourceRef(('root',str(v))), physical_tag=tag)
    axes=(axis(i,'parallel_element',64 if extent is None else extent(k)),
          axis(j,'parallel_element',64),axis(tx,'thread',256,'threadIdx.x'),
          axis(bx,'coherent_parameter',256),axis(k,'sequential',4))
    context=NS(axes=axes,expressions=snapshot_expressions(ExpressionContext({})),
               empty=False,predicates=())
    return t,NS(context=context),i,j,tx,bx,k


@pytest.mark.parametrize('bound,expected', [(0,0),(32,2048),(64,4096)])
def test_element_count_is_not_thread_membership_or_invocations(bound,expected):
    from tilesight_for_tilelang.semantics.workload.logical_domains import logical_element_domain
    from tilesight_for_tilelang.semantics.workload.ws_ledger.domains import select_rounds
    from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    t,node,i,j,tx,bx,k=fixture()
    predicates=((tx>=128,True,(),'participant'),(i<bound,True,(),'coordinate'))
    query=logical_element_domain(node,{},predicates=predicates)
    assert query.count==expected and query.status=='exact'
    domain=ParticipantDomain(('threadIdx.x',),Box(((128,256),)),True,False)
    op=NS(activation='active',bindings=(),context=node,participants=domain,
          predicates=predicates,operand_guards=())
    assert select_rounds(op,None,{},occurrence_predicates=query.occurrence_predicates).count==1
    assert op.predicates==predicates and op.participants is domain


def test_false_mixed_conjunction_remains_unknown_not_two_independent_guards():
    from tilesight_for_tilelang.semantics.workload.logical_domains import logical_element_domain
    t,node,i,j,tx,bx,k=fixture()
    query=logical_element_domain(node,{},predicates=((t.And(tx<128,i<32),False,(),'coordinate'),))
    assert query.status=='unresolved' and not query.occurrence_predicates
    assert query.issues==('logical_thread_mixed_predicate_unresolved',)


def test_symbolic_element_extent_is_specialized_each_round_and_cta():
    from tilesight_for_tilelang.semantics.workload.logical_domains import logical_element_domain
    t,node,i,j,tx,bx,k=fixture(lambda k:k+1)
    for round in range(4):
        q=logical_element_domain(node,{k:round,bx:1},predicates=((i+bx<3,True,(),'coordinate'),))
        assert q.status=='exact' and q.count==min(round+1,2)*64


def test_unresolved_logical_selection_never_uses_full_tile_formula():
    from tilesight_for_tilelang.semantics.workload.projection import project_quantities
    from tilesight_for_tilelang.semantics.scheduling_plan.instance_inputs import InstanceInput
    from tilesight_for_tilelang.semantics.contracts import LocalWorkQuantity
    from tilesight_for_tilelang.semantics.workload.binding import SourceWork
    q=LocalWorkQuantity('read_bytes','bytes',2,'constant','scalar_invocation')
    source=SourceWork('s',NS(quantities=(q,),attributes=()),'logical_elements',4096,(8192,))
    quantities,issues=project_quantities(source,InstanceInput('i','s',(),(1,1),
                                         logical_count_status='unresolved'))
    assert quantities[0].value is None and quantities[0].domain_count is None
    assert 'logical_element_selection_unresolved' in issues


def test_ws_integration_uses_element_count_per_round_and_weight_once():
    from tilesight_for_tilelang.semantics.workload.ws_ledger.projection import integrate
    from tilesight_for_tilelang.semantics.workload.ws_ledger.domains import WorkDomain
    from tilesight_for_tilelang.semantics.workload.binding import SourceWork
    from tilesight_for_tilelang.semantics.contracts import LocalWorkQuantity
    t,node,i,j,tx,bx,k=fixture()
    q=LocalWorkQuantity('read_bytes','bytes',2,'constant','scalar_invocation')
    source=SourceWork('s',NS(quantities=(q,),attributes=()),'logical_elements',4096,(8192,))
    op=NS(instance_id='i',context=node,bindings=(),cost_weight=(3,2),participants=None,
          predicates=((i<k+1,True,(),'coordinate'),))
    totals,average,variable,issues=integrate(source,op,NS(header=NS(variable=k)),
                                          WorkDomain(((0,4),)),{},100)
    assert not issues and totals[0].value==10*64*2*1.5
    assert average[0].value==totals[0].value/4 and variable
