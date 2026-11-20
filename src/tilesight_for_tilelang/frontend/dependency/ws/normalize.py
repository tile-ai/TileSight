"""Prove compact slot/phase streams from frozen contexts and operands.

Only small inner domains and residue classes are visited. Main loop events
are never cloned. A fresh Analyzer proves scalar formulas over each residue's
entire finite domain; a few sampled iterations are never extrapolated.
"""
from itertools import product
from math import lcm, prod
from ..facts import integer
from .series import intersection


class Pending(Exception):
    pass


def variables(facts, expr):
    result = set()
    if hasattr(expr, 'dtype'):
        facts.t.stmt_functor.post_order_visit(expr, lambda x: result.add(x) if type(x).__name__ == 'Var' else None)
    return result


def period(facts, expr, axis):
    """Safe over-approximation of a bounded quotient/remainder period."""
    if not hasattr(expr, 'dtype') or axis not in variables(facts, expr):
        return 1
    kind = type(expr).__name__
    if kind == 'Call' and getattr(expr.op,'name','').split('.')[-1] == 'bitwise_and':
        mask = integer(expr.args[1])
        value = expr.args[0]
        if mask is None:
            mask, value = integer(expr.args[0]), expr.args[1]
        if mask is not None and mask >= 0:
            return period(facts, value, axis) * (1 << mask.bit_length())
    if kind in ('FloorDiv','FloorMod','Div','Mod'):
        n = integer(expr.b)
        if n is None or n <= 0:
            raise Pending('ws_protocol_period_unresolved')
        return period(facts, expr.a, axis) * n
    children = []
    if kind == 'Not':children += [expr.a]
    elif hasattr(expr,'a') and hasattr(expr,'b'):children += [expr.a,expr.b]
    elif kind == 'Call':children += list(expr.args)
    elif kind == 'Cast':children += [expr.value]
    return lcm(*(period(facts,x,axis) for x in children)) if children else 1


def scalar(fact):
    if fact is None or fact.state != 'known' or not hasattr(fact.value,'dtype') and not isinstance(fact.value,(int,bool)):
        raise Pending('ws_protocol_value_unresolved')
    return fact.value


def simplify(facts, analyzer, expr):
    """Expose scalar low-bit masks to arithmetic proofs, then fold constants."""
    def fold(node):
        if type(node).__name__=='Call' and len(node.args)==2:
            name=getattr(node.op,'name','').split('.')[-1]
            values=[integer(analyzer.simplify(x)) for x in node.args]
            if name=='bitwise_and':
                mask, value = values[1], node.args[0]
                if mask is None:
                    mask, value = values[0], node.args[1]
                dtype=str(node.dtype)
                prefix='uint' if dtype.startswith('uint') else 'int'
                bits=dtype[len(prefix):] if dtype.startswith(prefix) else ''
                if (mask is not None and mask >= 0 and mask & (mask+1) == 0
                        and bits.isdigit() and mask+1 < (1 << (int(bits)-(prefix=='int')))):
                    return analyzer.simplify(facts.t.floormod(value,facts.t.const(mask+1,dtype)))
            if all(x is not None for x in values):
                a,b=values
                value={'bitwise_xor':lambda:a^b,'bitwise_and':lambda:a&b,
                       'bitwise_or':lambda:a|b}.get(name)
                if value:return facts.t.const(value(),str(node.dtype))
        return node
    result=analyzer.simplify(expr)
    return analyzer.simplify(facts.t.stmt_functor.ir_transform(facts.t.Evaluate(result),None,fold).value)


def check_arithmetic(facts, analyzer, expr):
    """Do not use unbounded-integer periodic identities across source overflow."""
    missing=[]
    def visit(node):
        kind=type(node).__name__;dtype=str(getattr(node,'dtype',''))
        if kind not in ('Add','Sub','Mul','Cast'):
            return
        if not dtype.startswith('int') or not dtype[3:].isdigit():
            missing.append('ws_protocol_integer_domain_unresolved')
            return
        bits=int(dtype[3:])
        def bound(x):
            b=analyzer.const_int_bound(x)
            return int(b.min_value),int(b.max_value)
        if kind=='Cast':low,high=bound(node.value)
        else:
            al,ah=bound(node.a);bl,bh=bound(node.b)
            if kind=='Add':low,high=al+bl,ah+bh
            elif kind=='Sub':low,high=al-bh,ah-bl
            else:
                corners=(al*bl,al*bh,ah*bl,ah*bh);low,high=min(corners),max(corners)
        if low<-(1<<(bits-1)) or high>=(1<<(bits-1)):
            missing.append('ws_protocol_integer_overflow_unresolved')
    facts.t.stmt_functor.post_order_visit(expr,visit)
    if missing:raise Pending(missing[0])


def activation_pieces(facts, guards, axis, span, work, budget):
    """Prove finite guard intervals within a residue, without event expansion.

    Periodic slot/phase proofs and finite activation cuts are different facts.
    For example k == 0 is not constant over a residue but has one finite active
    interval. Every accepted interval is proved over its entire domain.
    """
    pending=[span];pieces=[];t=facts.t
    while pending:
        row=pending.pop();q=t.Var('ws_activation_ordinal','int64')
        analyzer=facts.q.tvm.arith.Analyzer()
        analyzer.bind(q,facts.q.tvm.ir.Range(0,row['count']))
        coordinate=t.Cast(str(axis.dtype),row['first']+row['step']*q)
        values=[integer(simplify(facts,analyzer,t.stmt_functor.substitute(g,{axis:coordinate})))
                for g in guards]
        work[0]+=1
        if work[0]>budget:raise Pending('ws_protocol_scalar_proof_budget')
        if 0 in values:continue
        if all(v is not None for v in values):pieces.append(row);continue
        if row['count']==1:raise Pending('ws_protocol_activation_unresolved')
        half=row['count']//2
        pending.append(dict(row,first=row['first']+half*row['step'],count=row['count']-half))
        pending.append(dict(row,count=half))
    return pieces


def slot_expression(facts, resource):
    storage=resource.get('storage_ref')
    if not storage or len(resource.get('offsets',()))!=1:
        raise Pending('ws_barrier_slot_unresolved')
    view=facts.m.views.get(resource.get('view_ref'),{})
    if len(view.get('shape',()))!=1 or view.get('dtype')!=facts.m.storages[storage]['dtype']:
        raise Pending('ws_barrier_layout_unresolved')
    strides=view.get('strides',())
    return resource['offsets'][0]*(strides[0] if strides else 1)+view['element_offset']


def normalize(facts, prepared, budget=256):
    streams, boundaries, requirements, pending_effects = [], [], [], []
    m, t = facts.m, facts.t
    for record in prepared.protocol_inputs:
        if record['mechanism'] != 'mbarrier':
            continue
        eid = record['event_ref']; event = prepared.events[eid]
        resource = record.get('resource') or {}
        storage = resource.get('storage_ref')
        reduced, known_slot = [], None
        try:
            slot=slot_expression(facts,resource)
            known_slot=integer(facts.q.tvm.arith.Analyzer().simplify(slot))
            domain = event.participants.value or {}
            count_fact=domain.get('count')
            if count_fact and count_fact.state=='known' and integer(count_fact.value)==0:
                continue
            activation=domain.get('activation')
            if activation and activation.state=='known' and integer(activation.value)==0:
                continue
            chain = prepared.event_placements[eid]['loop_refs']
            if not chain:
                boundaries.append(dict(record,physical_slot=known_slot))
                from .boundaries import once
                row=once(facts,prepared,record,event,known_slot)
                if row:streams.append(row)
                continue
            if any(prepared.loops[r]['empty'] for r in chain):
                continue
            # This is a candidate axis, not a selected WS loop group. It is
            # admitted only after proving at most one occurrence per round;
            # channel coupling subsequently supplies role-loop membership.
            loop = prepared.loops[chain[0]]
            axis = loop['axis']
            if axis is None:
                raise Pending('ws_protocol_loop_domain_unresolved')
            lo, count = integer(axis['lower'].value), integer(axis['extent'].value)
            if lo is None or count is None or axis.get('step',1) != 1:
                raise Pending('ws_protocol_loop_domain_unresolved')
            if count <= 0:
                continue
            main = m.symbol_objects[axis['axis_id']]
            dtype=str(main.dtype)
            if not dtype.startswith('int') or not dtype[3:].isdigit():
                raise Pending('ws_protocol_coordinate_dtype_unresolved')
            bits=int(dtype[3:])
            if bits>64 or lo<-(1<<(bits-1)) or lo+count-1>=(1<<(bits-1)) or count>=(1<<63):
                raise Pending('ws_protocol_coordinate_range_unresolved')
            inner, ranges, domain_guards = [], [], []
            domain_analyzer = facts.q.tvm.arith.Analyzer()
            domain_analyzer.bind(main, facts.q.tvm.ir.Range(lo, count))
            for ref in chain[1:]:
                a = prepared.loops[ref]['axis']
                lower, extent = (integer(a['lower'].value),integer(a['extent'].value)) if a else (None,None)
                if not a or a.get('step',1) != 1:
                    raise Pending('ws_protocol_inner_domain_unresolved')
                coordinate = m.symbol_objects[a['axis_id']]
                if lower is None or extent is None:
                    start, length = scalar(a['lower']), scalar(a['extent'])
                    if not (variables(facts, start) | variables(facts, length)) <= {main, *inner}:
                        raise Pending('ws_protocol_inner_domain_unresolved')
                    # Enumerate only a proved finite envelope. Actual membership
                    # remains a predicate over the outer coordinate; no task
                    # body or scheduling event is cloned or averaged here.
                    start_bound = domain_analyzer.const_int_bound(start)
                    end_bound = domain_analyzer.const_int_bound(start + length)
                    lower, upper = int(start_bound.min_value), int(end_bound.max_value)
                    if lower <= -(1 << 63) or upper >= (1 << 63) or upper-lower > budget:
                        raise Pending('ws_protocol_scalar_proof_budget')
                    extent = max(0, upper-lower)
                    domain_guards.extend((coordinate >= start, coordinate < start+length))
                if extent < 0:
                    raise Pending('ws_protocol_inner_domain_unresolved')
                inner.append(coordinate);ranges.append(range(lower,lower+extent))
                if extent:
                    domain_analyzer.bind(coordinate, facts.q.tvm.ir.Range(lower, extent))
            if prod(map(len,ranges)) > budget:
                raise Pending('ws_protocol_scalar_proof_budget')
            from ..participation import membership_known
            if not membership_known(domain):
                raise Pending('ws_protocol_participants_unresolved')
            guards = list(domain_guards)
            for ref, polarity in domain.get('activation_guards',()):
                # Resolve at the predicate's defining context, not under its
                # own asserted truth at this operation.
                ctx = m.contexts[m.expression_contexts.get(ref,event.context_ref)]
                value = scalar(facts.q.resolve(ref,ctx,'structure'))
                guards.append(value if polarity else t.Not(value))
            phase = scalar(record.get('parameters',{}).get('arg:1',{}).get('value')) if record['action']=='wait' else None
            values = [slot] + ([] if phase is None else [phase])
            rows, work = [], [0]
            for point in product(*ranges):
                bindings = dict(zip(inner,[t.const(v,str(s.dtype)) for s,v in zip(inner,point)]))
                def sub(expr, mapping):
                    return t.stmt_functor.substitute(expr,mapping) if hasattr(expr,'dtype') else t.const(expr,'int32')
                exprs = [sub(x,bindings) for x in values+guards]
                source_analyzer=facts.q.tvm.arith.Analyzer()
                source_analyzer.bind(main,facts.q.tvm.ir.Range(lo,count))
                # Inner coordinates may prove an occurrence inactive (e.g.
                # k == 2 inside a 64-round loop). Discard that empty domain
                # before spending residue-splitting work on the main axis.
                for guard in exprs[len(values):]:
                    check_arithmetic(facts,source_analyzer,guard)
                if any(integer(simplify(facts,source_analyzer,g))==0 for g in exprs[len(values):]):
                    continue
                for expr in exprs:
                    check_arithmetic(facts,source_analyzer,expr)
                stride = lcm(*(period(facts,x,main) for x in exprs))
                # A finite-domain simplification can remove `% 2` from a
                # binary phase (e.g. j//2 for 0 <= j < 4). Preserve both phase
                # classes in the proof domain even in that representation.
                if phase is not None and main in variables(facts, exprs[1]):
                    modulo=[]
                    t.stmt_functor.post_order_visit(exprs[1],lambda x:modulo.append(x)
                        if type(x).__name__ in ('FloorMod','Mod') and main in variables(facts,x) else None)
                    if not modulo:
                        stride=lcm(stride,2*period(facts,exprs[1],main))
                if stride > budget:
                    raise Pending('ws_protocol_scalar_proof_budget')
                for residue in range(min(stride,count)):
                    first = lo+residue; n = (lo+count-1-first)//stride+1
                    reduced=exprs
                    pieces=activation_pieces(facts,exprs[len(values):],main,
                        dict(first=first,step=stride,count=n),work,budget)
                    for piece in pieces:
                        q = t.Var('ws_residue_ordinal','int64')
                        coordinate = t.Cast(str(main.dtype),piece['first']+stride*q)
                        a = facts.q.tvm.arith.Analyzer()
                        a.bind(q,facts.q.tvm.ir.Range(0,piece['count']))
                        reduced = [simplify(facts,a,sub(x,{main:coordinate})) for x in exprs]
                        concrete = [integer(x) for x in reduced[:len(values)]]
                        if any(x is None for x in concrete):
                            raise Pending('ws_barrier_slot_or_phase_unresolved')
                        if phase is not None and concrete[1] not in (0,1):
                            raise Pending('ws_barrier_phase_invalid')
                        inner_bindings=tuple((r,int(v)) for r,v in zip(chain[1:],point))
                        from .memory import order_key
                        rows.append(dict(event_ref=eid,storage_ref=storage,slot=concrete[0],
                            phase=concrete[1] if phase is not None else None,action=record['action'],
                            loop_ref=chain[0],axis_id=axis['axis_id'],**piece,
                            source_ordinal=prepared.event_placements[eid]['source_ordinal'],
                            inner_bindings=inner_bindings,
                            execution_order=order_key(facts,prepared,event,dict(inner_bindings))))
            if any(a['inner_bindings']==b['inner_bindings'] and intersection(a,b)
                   for i,a in enumerate(rows) for b in rows[i+1:]):
                raise Pending('ws_protocol_multiple_occurrences_per_round')
            streams.extend(rows)
        except Pending as exc:
            pending_effects.append(dict(event_ref=eid,storage_ref=storage,slot=known_slot,action=record['action'],
                needed='slot_phase_activation_domain',reason=str(exc)))
            requirements.append(dict(code=str(exc),owner=eid,storage_ref=storage,slot=known_slot,
                consumer='ws_protocol_stream',needed='slot_phase_activation_domain',residual_expressions=tuple(reduced)))
    external=[]
    for row in prepared.external_protocol_refs:
        record=row['protocol'];slot=None
        try:
            slot=integer(facts.q.tvm.arith.Analyzer().simplify(slot_expression(facts,record.get('resource') or {})))
            from .boundaries import once
            event=facts.event(row['operation_ref'],{},'')
            effect=once(facts,prepared,record,event,slot,external=True)
            if effect:streams.append(effect)
        except Pending as exc:
            pending_effects.append(dict(event_ref=record['event_ref'],
                storage_ref=(record.get('resource') or {}).get('storage_ref'),slot=slot,action=record['action'],
                needed='boundary_placement_activation_phase',reason=str(exc)))
            requirements.append(dict(code=str(exc),owner=record['event_ref'],
                storage_ref=(record.get('resource') or {}).get('storage_ref'),slot=slot,
                consumer='ws_protocol_boundary',needed='boundary_placement_activation_phase'))
        external.append(dict(record,physical_slot=slot))
    return dict(streams=tuple(streams),boundary_inputs=tuple(boundaries),
                external_boundary_inputs=tuple(external),pending_effects=tuple(pending_effects),requirements=requirements)
