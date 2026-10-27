"""Ordering assumptions supplement facts without changing operation semantics."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.contracts import ParticipantOrdering
from tilesight_for_tilelang.semantics.scheduling_plan.conservative.policy import normalize_participant_ordering
from test_pipeline_protocols import domain


def query(d, **changes):
    return replace(ParticipantOrdering('barrier','Add',0,'release',d,domain(0,64),
                                      'named_barrier',True), **changes)


def test_normalization_retains_original_facts_and_query_identity():
    d=replace(domain(0,64),definite=False,reasons=('depends_on_k',))
    facts=query(d)
    modeled=normalize_participant_ordering(facts)
    assert modeled.query is facts and modeled.query.domain is d
    assert modeled.modeled_bounds==d.box.bounds
    assert modeled.decision.disposition=='emit' and modeled.decision.interpretation=='conservative'
    assert not d.definite and not modeled.decision.establishes_coverage
    exact=normalize_participant_ordering(query(replace(d,definite=True)))
    assert exact.decision.interpretation=='precise'
    assert exact.modeled_bounds==modeled.modeled_bounds


@pytest.mark.parametrize('changes', [dict(protocol_kind='wait'),dict(ordinary_supported=False)])
def test_other_semantic_obligations_do_not_inherit_ordering_assumptions(changes):
    facts=query(replace(domain(0,64),definite=False),**changes)
    assert normalize_participant_ordering(facts).decision.disposition=='unresolved'


def test_incompatible_frame_is_not_adopted():
    d=replace(domain(0,64),definite=False,frame=('threadIdx.y',))
    result=normalize_participant_ordering(query(d))
    assert result.decision.reason=='protocol_domain_comparison_unresolved'
    with pytest.raises(ValueError,match='purpose'):
        normalize_participant_ordering(query(d,purpose='arrival_count'))


@needs_tilelang
def test_native_symbolic_thread_load_add_store_keeps_semantics_and_orders_add():
    from test_pipeline_native import native, run, ids
    tvm,t=native();tx=t.Var('tx','int32')
    thread=t.IterVar(tvm.ir.Range(0,256),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    s=t.decl_buffer((256,),'int32',scope='shared',name='histogram')
    a=t.decl_buffer((1,),'int32',scope='local',name='l_val')
    barrier=t.Evaluate(t.call_intrin('int32','tirx.tvm_storage_sync','shared',3,256))
    def body(k):
        offset=t.shift_left(t.IntImm('int32',1),k)
        return t.SeqStmt([barrier,t.IfThenElse(tx < 256-offset,
            t.BufferStore(a,s[tx]+s[tx+offset],[0]),None)])
    p2,same,report=run(body,thread=thread)
    adds=[op for op in same.projection.operations if isinstance(op.endpoint.operation.site.expression,t.Add)
          and len([e for e in same.relations if e.target==op.endpoint.endpoint_id and
                   any(r[0]=='expression_value' for r in e.reasons)])==2]
    assert adds
    b=ids(same,'tirx.tvm_storage_sync')[0]
    protocol_by_id={p.endpoint:p for p in same.protocol_events}
    for op in adds:
        identity=op.endpoint.endpoint_id
        assert protocol_by_id[identity].ordinary_supported
        assert not protocol_by_id[identity].memory
        assert not op.domain.definite
        edges=[e for e in same.protocols.relations if e.source==b and e.target==identity]
        assert edges and all(e.decisions for e in edges)
    assert not same.protocols.diagnostics
    assert report['summary']['unresolved_requirement_count']==0
