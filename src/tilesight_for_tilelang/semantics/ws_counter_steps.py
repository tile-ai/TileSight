"""Exact, finite constant-step counter summaries for prepared WS task domains."""
from dataclasses import replace
from .contracts import QueryLoopSummary
from .ws_value_queries import with_coordinate


def summarize(values, record, expected, overrides, start, count, current, variable,
              coordinate_id, at_entry):
    t,resolver=values.t,values.resolver
    dtype=str(expected.dtype)
    if dtype not in ('int32','int64') or count<=0:
        return None
    from tilelang import tvm
    analyzer=tvm.arith.Analyzer()

    def constant(value):
        """Fold already-resolved integer constants, never execute a value read."""
        if value.status not in ('constant','symbolic'):return None
        arithmetic=(t.Add,t.Sub,t.Mul,t.Min,t.Max,t.Div,t.Mod,t.FloorDiv,t.FloorMod,
                    t.EQ,t.NE,t.LT,t.LE,t.GT,t.GE,t.And,t.Or)
        division=(t.Div,t.Mod,t.FloorDiv,t.FloorMod)
        def safe(expr):
            if isinstance(expr,t.IntImm):return True
            if isinstance(expr,t.Cast):return str(expr.dtype).startswith(('int','uint','bool')) and safe(expr.value)
            if isinstance(expr,t.Not):return safe(expr.a)
            if isinstance(expr,t.Select):return all(safe(x) for x in (expr.condition,expr.true_value,expr.false_value))
            if not isinstance(expr,arithmetic) or not safe(expr.a) or not safe(expr.b):return False
            if isinstance(expr,division):
                denominator=analyzer.simplify(expr.b)
                return isinstance(denominator,t.IntImm) and int(denominator)!=0
            return True
        if not safe(value.expression):return None
        folded=analyzer.simplify(value.expression)
        return int(folded) if isinstance(folded,t.IntImm) else None
    memo={};active=set();definitions=[];references=[]

    def cell(load):
        return (isinstance(load,t.BufferLoad) and load.buffer.same_as(expected.buffer)
            and (load.predicate is None or isinstance(load.predicate,t.IntImm) and bool(int(load.predicate)))
            and len(load.indices)==len(expected.indices) and all(
                isinstance(a,t.IntImm) and isinstance(b,t.IntImm) and int(a)==int(b)
                for a,b in zip(load.indices,expected.indices)))

    def depends_on_counter(uid, seen=None):
        seen=set() if seen is None else seen
        if uid in seen:return True
        seen=seen|{uid}
        for ref in resolver.uses[uid].references:
            if ref.symbol_id==record.symbol_id:return True
            d=resolver.definitions.get(ref.definition_id)
            if d is not None:
                if d.value_use and depends_on_counter(d.value_use,seen):return True
                if d.condition_use and depends_on_counter(d.condition_use,seen):return True
                if d.alternatives:return True  # No guessing through unrelated mutable joins.
        return False

    def compile_step(identity, boundary):
        # The target cell is fixed for this entire compilation. A definition
        # can be visited relative to distinct nested loop-body boundaries.
        key=(identity,boundary)
        if identity is None or key in active or len(active)>=32:return None
        if key in memo:return memo[key]
        active.add(key)
        d=resolver.definitions[identity];result=None
        if d.kind=='loop_body' and d.loop_source==boundary and d.symbol_id==record.symbol_id:
            result=('entry',)
        elif (d.kind=='loop_exit' and d.symbol_id==record.symbol_id
              and len(d.loop_source.path)>len(boundary.path)
              and d.loop_source.path[:len(boundary.path)]==boundary.path):
            loop=resolver.loops.get(d.loop_source)
            coordinate=next((x for x in resolver.index.definitions
                if x.kind=='coordinate' and x.source==d.loop_source),None)
            if (loop is not None and coordinate is not None
                    and loop.attribute('thread_binding') is None
                    and loop.attribute('kind') in (t.ForKind.SERIAL,t.ForKind.UNROLLED)):
                alternatives=dict(d.alternatives)
                parent=compile_step(alternatives.get('entry'),boundary)
                body=compile_step(alternatives.get('iteration_exit'),d.loop_source)
                if parent is not None and body is not None:
                    result=('loop',d.loop_source,coordinate.definition_id,parent,body)
        elif d.kind in ('join','conditional_store','block_join') and d.symbol_id==record.symbol_id:
            alternatives=dict(d.alternatives)
            if set(alternatives)=={'then','else'} and d.condition_use and not depends_on_counter(d.condition_use):
                left=compile_step(alternatives['then'],boundary);right=compile_step(alternatives['else'],boundary)
                if left is not None and right is not None:
                    result=('branch',d.condition_use,left,right)
        elif d.kind in ('scalar','memory_write') and d.single_cell_write and d.target_view is not None and d.target_view.same_as(expected.buffer):
            indices=[resolver.by_operand.get((d.source,'index:'+str(i))) for i in range(len(expected.indices))]
            exact=all(uid is not None and isinstance(resolver.uses[uid].expression,t.IntImm)
                and isinstance(x,t.IntImm) and int(resolver.uses[uid].expression)==int(x)
                for uid,x in zip(indices,expected.indices))
            use=resolver.uses[d.value_use];expr=use.expression
            if exact and isinstance(expr,(t.Add,t.Sub)):
                load,delta=None,None
                if cell(expr.a) and isinstance(expr.b,t.IntImm):
                    load=expr.a;delta=int(expr.b)*(1 if isinstance(expr,t.Add) else -1)
                elif isinstance(expr,t.Add) and isinstance(expr.a,t.IntImm) and cell(expr.b):
                    load=expr.b;delta=int(expr.a)
                reads=[r for r in use.references if isinstance(r.expression,t.BufferLoad)]
                if load is not None and len(reads)==1 and cell(reads[0].expression):
                    parent=compile_step(reads[0].definition_id,boundary)
                    if parent is not None:
                        result=('add',delta,parent)
                        references.append(reads[0].reference_id)
        active.remove(key);memo[key]=result
        if result is not None:definitions.append(identity)
        return result

    program=compile_step(dict(record.alternatives).get('iteration_exit'),record.loop_source)
    if program is None:return None
    parts=[];visits=0
    # (net delta, minimum intermediate delta, maximum, absolute delta sum).
    # Preserve intermediate states even when nested updates cancel out.
    zero=(0,0,0,0)
    def compose(a,b):
        return (a[0]+b[0],min(a[1],a[0]+b[1]),max(a[2],a[0]+b[2]),a[3]+b[3])

    def increment(program,coordinates):
        nonlocal visits
        visits+=1
        if visits>values.limit:return None
        if program[0]=='entry':return zero
        if program[0]=='add':
            prior=increment(program[2],coordinates);delta=program[1]
            return None if prior is None else compose(prior,(delta,min(0,delta),max(0,delta),abs(delta)))
        if program[0]=='loop':
            source,axis,parent,body=program[1:]
            domain=values.prepared_domain(source,coordinates) if values.prepared_domain is not None else None
            if domain is None or not 0<=domain.extent<=values.limit:return None
            result=increment(parent,coordinates)
            if result is None:return None
            for i in range(domain.minimum,domain.minimum+domain.extent):
                step=increment(body,with_coordinate(coordinates,axis,i))
                if step is None:return None
                result=compose(result,step)
            return result
        condition=values.use(program[1],coordinates)
        selected=constant(condition)
        if selected is None:return None
        parts.append(condition)
        return increment(program[2] if bool(selected) else program[3],coordinates)

    transitions=[]
    for i in range(start,start+count):
        step=increment(program,with_coordinate(overrides,coordinate_id,i))
        if step is None:return None
        transitions.append(step)
    steps=[x[0] for x in transitions]
    entry=at_entry()
    initial=constant(entry)
    if initial is None:return None
    prefix=[0]
    for step in steps:prefix.append(prefix[-1]+step)
    bits=int(dtype[3:]);lo,hi=-(2**(bits-1)),2**(bits-1)-1
    # Defer wrapping counters; Python accumulation is used only after checking
    # every reachable state and every intermediate constant-step prefix.
    full=zero
    for step in transitions:full=compose(full,step)
    if not lo<=initial+full[1]<=initial+full[2]<=hi or full[3]>=2**63:
        return None
    if record.kind=='loop_exit':expression=t.IntImm(dtype,initial+prefix[-1])
    elif current is not None:
        if not start<=current<start+count:return None
        expression=t.IntImm(dtype,initial+prefix[current-start])
    else:
        ordinal=t.Cast('int64',variable)-t.IntImm('int64',start)
        expression=t.IntImm('int64',initial)
        offset=0
        while offset<count:
            end=offset+1
            while end<count and steps[end]==steps[offset]:end+=1
            if steps[offset]:
                length=t.Min(t.Max(ordinal-offset,t.IntImm('int64',0)),t.IntImm('int64',end-offset))
                expression+=length*t.IntImm('int64',steps[offset])
            offset=end
        expression=t.Cast(dtype,expression)
    result=values.finish(expression,(entry,*parts))
    summary=QueryLoopSummary(record.definition_id,record.loop_source,'ws_exact_counter_prefix',
        initial,steps[0] if len(set(steps))==1 else None,initial+prefix[-1],count)
    return replace(result,definitions=tuple(dict.fromkeys((*result.definitions,*definitions))),
        references=tuple(dict.fromkeys((*result.references,*references))),
        summaries=tuple(dict.fromkeys((*result.summaries,summary))))
