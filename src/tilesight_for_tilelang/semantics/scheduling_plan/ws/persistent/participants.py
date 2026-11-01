"""Refresh derived membership after task-bound condition queries, within P1."""
from dataclasses import replace
from ....contracts import ScopedExpr
from ....participant_domains import specialize_participants


def bind_participants(node, bindings, predicates):
    from tilelang import tvm
    t=tvm.tirx
    prepared=[]
    for value,polarity,_,_ in predicates:
        if type(value) in (int,bool):
            value=t.const(bool(value),'bool')
        effective=None if value is None else value if polarity else t.Not(value)
        prepared.append(ScopedExpr(effective,effective,node.source,
            status='unresolved' if effective is None else 'symbolic'))
    # Only the derived participant cache changes. Source status, actor axes and
    # ranges remain authoritative; unknown and mixed thread/round terms survive.
    private=replace(node,context=replace(node.context,participants=None,predicates=tuple(prepared)))
    return specialize_participants(private,bindings)
