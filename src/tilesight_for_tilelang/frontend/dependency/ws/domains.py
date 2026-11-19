"""WS occurrence domains from frozen activation facts.

Scalar residue proofs select inner slot variants; source events are never
expanded. Irregular action counts remain a queue-specific obligation.
"""
from math import lcm
from ..facts import integer
from .normalize import Pending, scalar, period, simplify, check_arithmetic, activation_pieces, variables
from .series import lattice, intersection
from ..inner_loops import paths, exact_bindings, signature, InnerLoopPending


def matches_endpoint(view, relation, side):
    key = side + '_inner_bindings'
    return key not in relation or tuple(view.get('inner_bindings', ())) == tuple(relation[key])


def occurrences(facts, prepared, event, budget=256, *, data=False):
    m,t=facts.m,facts.t
    domain=event.participants.value or {}
    count=domain.get('count');active=domain.get('activation')
    if count and count.state=='known' and integer(count.value)==0:return []
    if active and active.state=='known' and integer(active.value)==0:return []
    if not data and (not domain.get('exact_membership_when_active') or domain.get('joint_guards')):
        raise Pending('ws_queue_participants_unresolved')
    guards=[];assumptions=[]
    if data and (not domain.get('exact_membership_when_active') or domain.get('joint_guards')):
        assumptions.append('data_participation_possible')
    for ref,polarity in domain.get('activation_guards',()):
        ctx=m.contexts[m.expression_contexts.get(ref,event.context_ref)]
        try:value=scalar(facts.q.resolve(ref,ctx,'structure'))
        except Pending:
            if not data:raise
            assumptions.append('data_activation_possible');continue
        guards.append(value if polarity else t.Not(value))
    chain=prepared.event_placements[event.event_id]['loop_refs']
    if not chain:
        a=facts.q.tvm.arith.Analyzer()
        values=[integer(simplify(facts,a,g)) for g in guards]
        if 0 in values:return []
        if None in values:
            if not data:raise Pending('ws_queue_activation_unresolved')
            assumptions.append('data_activation_possible')
        return [dict(first=0,step=1,count=1,inner_bindings=(),assumptions=tuple(sorted(set(assumptions))))]
    if any(prepared.loops[r]['empty'] for r in chain):return []
    axis=prepared.loops[chain[0]]['axis']
    lo,n=(integer(axis['lower'].value),integer(axis['extent'].value)) if axis else (None,None)
    if lo is None or n is None or axis.get('step',1)!=1:
        raise Pending('ws_queue_loop_domain_unresolved')
    if n<=0:return []
    main=m.symbol_objects[axis['axis_id']];dtype=str(main.dtype)
    if not dtype.startswith('int') or not dtype[3:].isdigit():
        raise Pending('ws_queue_coordinate_domain_unresolved')
    bits=int(dtype[3:])
    if bits>64 or lo<-(1<<(bits-1)) or lo+n-1>=(1<<(bits-1)) or n>=(1<<63):
        raise Pending('ws_queue_coordinate_domain_unresolved')
    try:
        in_pipeline = chain[0] in prepared.loop_selection.get('candidate_loop_refs', ())
        instances=list(paths(facts, [(r,prepared.loops[r]['axis']) for r in chain[1:]],
            mode=prepared.policy.get('inner_loop_mode','cap16') if data and in_pipeline else 'full',
            budget=prepared.policy.get('inner_instance_budget',4096) if data else budget))
    except InnerLoopPending as exc:
        raise Pending('ws_queue_'+str(exc)) from exc
    def sub(expr,mapping):
        return t.stmt_functor.substitute(expr,mapping) if hasattr(expr,'dtype') else t.const(expr,'int32')
    rows=[];work=0;activation_work=[0]
    for items in instances:
        compressed=[x for x in items if x['actual_value'] is None]
        if any(prepared.loops[x['loop_ref']]['protocol_event_refs'] for x in compressed):
            raise Pending('ws_queue_inner_protocol_requires_exact_projection')
        bindings={m.symbol_objects[s]:t.const(v,str(m.symbol_objects[s].dtype)) for s,v in exact_bindings(items).items()}
        exprs=[sub(g,bindings) for g in guards]
        source=facts.q.tvm.arith.Analyzer();source.bind(main,facts.q.tvm.ir.Range(lo,n))
        checked=[];periods=[];local_assumptions=list(assumptions)
        if compressed:local_assumptions.extend(('inner_serial_cap16','inner_serial_may_access_domain'))
        for expr in exprs:
            try:
                check_arithmetic(facts,source,expr)
                span=period(facts,expr,main)
            except Pending as exc:
                if not data:raise
                # Data execution may remain possible. Exact integer/period
                # proofs are mandatory for protocol contributions, not an
                # admission condition for an ordinary guarded instruction.
                local_assumptions.extend(('data_activation_possible','data_guard_unproved:'+str(exc)))
                continue
            checked.append(expr);periods.append(span)
        exprs=checked;stride=lcm(*periods)
        if stride>budget:raise Pending('ws_queue_proof_budget')
        # The graph and memory views must retain exact finite coordinate guards
        # too. Data-dependent guards still use the existing possible-execution
        # policy; do not turn protocol facts back into a larger assumed domain.
        finite=all(variables(facts,x)<={main} for x in exprs)
        loads=[]
        for expr in exprs:
            t.stmt_functor.post_order_visit(expr,lambda x:loads.append(x) if isinstance(x,t.BufferLoad) else None)
        finite=finite and not loads
        for residue in range(min(stride,n)):
            first=lo+residue;count=(lo+n-1-first)//stride+1
            pieces=None
            if not data or finite:
                try:
                    pieces=activation_pieces(facts,exprs,main,
                        dict(first=first,step=stride,count=count),activation_work,budget)
                except Pending:
                    if not data:raise
            if pieces is not None:
                whole=lattice(pieces)
                if whole:pieces=[whole]
                rows.extend(dict(piece,inner_bindings=tuple((x['loop_ref'],x['actual_value']) for x in items
                    if x['actual_value'] is not None),inner_order=signature(items),inner_iterations=items,
                    assumptions=tuple(sorted(set(local_assumptions)))) for piece in pieces)
                continue
            q=t.Var('ws_queue_ordinal','int64');a=facts.q.tvm.arith.Analyzer()
            a.bind(q,facts.q.tvm.ir.Range(0,count))
            values=[integer(simplify(facts,a,sub(x,{main:t.Cast(dtype,first+stride*q)}))) for x in exprs]
            work+=1
            if work>budget:raise Pending('ws_queue_proof_budget')
            if 0 in values:continue
            if None in values and not data:raise Pending('ws_queue_activation_unresolved')
            rows.append(dict(first=first,step=stride,count=count,
                inner_bindings=tuple((x['loop_ref'],x['actual_value']) for x in items if x['actual_value'] is not None),
                inner_order=signature(items), inner_iterations=items, assumptions=tuple(sorted(set(
                    local_assumptions+(['data_activation_possible'] if None in values else []))))))
    return rows


def check_order(left,right):
    """A later inner-loop iteration can reverse source-statement order."""
    for a in left['occurrences']:
        for b in right['occurrences']:
            if not intersection(a,b):continue
            rb=dict(b['inner_bindings'])
            for ref,value in a['inner_bindings']:
                if ref not in rb:break
                if value<rb[ref]:break
                if value>rb[ref]:raise Pending('ws_queue_inner_order_unresolved')
