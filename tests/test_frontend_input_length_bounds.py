"""Input-table range models never become search exit values or addresses."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, analyze
from test_frontend_s4_count_models import loop_axis
from tilesight_for_tilelang.frontend.scenarios import select_scenarios
from tilesight_for_tilelang.frontend.query import Query

pytestmark = needs_tilelang


def source(*, form='mla', values=(0,1024,3072,5120,8192), mutate=False, exact=None, stride=1, index_domain=None):
    _,t=api()
    table=t.decl_buffer((5,),'int32',name='prefix')
    request=t.decl_buffer((1,),'int32',name='request')
    row=t.decl_buffer((1,),'int32',name='row')
    out=t.decl_buffer((1,),'int32',name='out')
    start,length,k=t.Var('start','int32'),t.Var('length','int32'),t.Var('k','int32')
    idx=request[0] if exact is None else t.IntImm('int32',exact)
    if index_domain is not None:idx=t.Var('request_axis','int32')
    ceiling=length if form=='mla' else t.min(length,length+row[0]+64-17)
    count=t.max(0,(t.min(ceiling,row[0]+64)+63)//64) if form=='mla' else t.max(0,(ceiling+63)//64)
    body=t.SeqStmt([t.Bind(start,table[idx]),t.Bind(length,table[idx+stride]-start),
        t.For(k,0,count,t.ForKind.SERIAL,t.BufferStore(out,k,[0]))])
    if mutate:body=t.SeqStmt([t.BufferStore(table,9,[0]),body])
    if index_domain is not None:body=t.For(idx,index_domain[0],index_domain[1],t.ForKind.SERIAL,body)
    m=analyze(body,(table,request,row,out),{'prefix':list(values)})
    return m,next(n for n in m.nodes.values() if n.kind=='loop' and m.symbols[n.attributes['axis_id']]['name']=='k')


@pytest.mark.parametrize('form',['mla','gqa'])
def test_unknown_search_exit_uses_maximum_adjacent_length_only_for_count(form):
    m,node=source(form=form)
    ref=node.expr_refs['extent']
    before=Query(m).resolve(ref,m.contexts[node.entry_context_ref],'structure')
    assert before.state=='unresolved'
    result=select_scenarios(m)
    model=result.nodes[node.node_id].attributes['extent_model']
    assert model['upper']==48
    assert model['exit_values']=='source_semantics_only'
    assert model['range_evidence'][0]['candidate_indices']==(0,3)
    assert model['range_evidence'][0]['length_range']==(1024,3072)
    assert model['range_evidence'][0]['index_basis']=='legal_input_table_access'
    assert int(loop_axis(result,node)['extent'].value)==48
    # The original range and the input-valued search result stay unresolved.
    assert Query(result).resolve(ref,result.contexts[result.nodes[node.node_id].entry_context_ref],'structure').state=='unresolved'
    assert 'extent_model' not in m.nodes[node.node_id].attributes
    req=next((r,e) for r,e in result.expressions.items() if e.opcode=='BufferLoad' and str(e.raw)=='request[0]')
    assert Query(result).resolve(req[0],result.contexts[result.expression_contexts[req[0]]]).state=='unresolved'


@pytest.mark.parametrize('change',[
    dict(mutate=True),dict(values=(0,1024,512,5120,8192)),dict(stride=2),
    dict(exact=-1),dict(exact=4),dict(values=(0,1024,3072,5120,2**31)),
    dict(values=(0,0,0,0,2**31-1)),
])
def test_invalid_or_unrelated_table_never_supplies_a_count_bound(change):
    m,node=source(**change)
    result=select_scenarios(m)
    assert 'extent_model' not in result.nodes[node.node_id].attributes


def test_exact_request_and_zero_work_keep_exact_results():
    _,t=api()
    for count in [0,3]:
        out=t.decl_buffer((1,),'int32',name='out');k=t.Var('k','int32')
        m=select_scenarios(analyze(t.For(k,0,count,t.ForKind.SERIAL,t.BufferStore(out,1,[0])),(out,)))
        assert not any(n.attributes.get('extent_model') for n in m.nodes.values())


def test_input_length_rule_is_not_applied_in_ws():
    m,node=source()
    for n in m.nodes.values():n.ws_scope='test-ws'
    result=select_scenarios(m)
    assert 'extent_model' not in result.nodes[node.node_id].attributes


def test_proved_candidate_subset_retains_correlated_adjacent_reads():
    from tilesight_for_tilelang.frontend.queries.input_length_bounds import input_length_bound
    m,node=source(index_domain=(1,2))
    result=input_length_bound(Query(m),node.expr_refs['extent'],m.contexts[node.entry_context_ref])
    assert result['range']==(0,32)
    proof=result['evidence'][0]
    assert proof['candidate_indices']==(1,2)
    assert proof['index_basis']=='proved_index_range'
