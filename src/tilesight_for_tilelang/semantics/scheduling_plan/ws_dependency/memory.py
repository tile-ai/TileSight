"""Forward role-local data frontiers over P1 access operands.

Cross-role shared handoffs belong to the addressed barrier protocol. This
pass only orders accesses by overlapping physical issuers. Unresolved address
overlap is conservative; it never turns thread-group traversal into ordering.
"""
from dataclasses import dataclass, replace, field
from collections import defaultdict
from .domains import occurrences, evaluator, DomainPending, _period
from .series import Series, equal_values, predecessors
from .data_domains import data_occurrences
from .protocol_values import mapped
from ...participant_domains import integer
from ..conservative.contracts import PositiveDistance
from ..conservative.policy import decide_dependency


@dataclass(frozen=True)
class Region:
    storage: str
    view: str
    bounds: tuple | None
    round_dependent: bool
    access: object = field(compare=False,repr=False,default=None)


@dataclass(frozen=True)
class Record:
    event: object
    region: Region
    mode: str
    completion_events: tuple = ()


def record_domain(record):
    # A copy's declared region belongs to the complete participant set, never
    # to each execution shard individually. Ordinary records stay per-thread.
    return (record.event.operation.participants if record.completion_events
            else record.event.participants)


def record_overlap(a, b):
    a, b = record_domain(a), record_domain(b)
    return a.frame == b.frame and all(max(x,u)<min(y,v)
        for (x,y),(u,v) in zip(a.box.bounds,b.box.bounds))


def participants_overlap(a,b):
    a,b=a.participants,b.participants
    return a.frame==b.frame and all(max(x,u)<min(y,v)
        for (x,y),(u,v) in zip(a.box.bounds,b.box.bounds))


def overlap(a,b):
    if a.storage!=b.storage:
        return False
    if a.view!=b.view or a.bounds is None or b.bounds is None:
        return True
    return all(max(x,u)<min(y,v) for (x,y),(u,v) in zip(a.bounds,b.bounds))


def covers(a,b):
    return a.storage==b.storage and a.view==b.view and a.bounds is not None and b.bounds is not None and all(
        x<=u and v<=y for (x,y),(u,v) in zip(a.bounds,b.bounds))


def region(event,access,rounds):
    from tilelang import tvm
    t=tvm.tirx
    loop=rounds.get(event.loop_refs[0]) if event.loop_refs else None
    minimum=integer(loop.minimum) if loop else 0
    count=integer(loop.extent) if loop else 1
    if minimum is None or count is None:
        raise DomainPending('local_access_loop_domain_unresolved')
    simplify,_,_=evaluator(event,loop,Series(minimum,1,max(count,1)))
    offsets=tuple(simplify(x) for x in access.offsets)
    extents=tuple(simplify(x) for x in access.extents)
    dependent=False
    if loop is not None and loop.source_variable is not None:
        env={b.variable:t.IntImm(b.variable.dtype,b.actual_value) for b in event.operation.bindings if b.actual_value is not None}
        for expr in (*access.offsets,*access.extents):
            if isinstance(expr,t.PrimExpr):
                variables=[]
                t.stmt_functor.post_order_visit(t.stmt_functor.substitute(expr,env),
                    lambda x:variables.append(x) if isinstance(x,t.Var) else None)
                dependent |= any(x.same_as(loop.source_variable) for x in variables)
    numbers=tuple((integer(a),integer(b)) for a,b in zip(offsets,extents))
    bounds=(tuple((a,a+b) for a,b in numbers) if numbers and all(a is not None and b is not None and b>=0
        for a,b in numbers) and access.form!='linear_span' else None)
    return Region(access.storage_ref,access.view_ref,bounds,dependent,access)


def affine_distance(a,b,rounds):
    """Positive overlapping distance interval for equal-slope affine regions.

    Selection is deferred until intersecting active occurrence domains.
    """
    from tilelang import tvm
    t=tvm.tirx
    loop=rounds[a.event.loop_refs[0]]
    lo,count=integer(loop.minimum),integer(loop.extent)
    sa,aa,q=evaluator(a.event,loop,Series(lo,1,count))
    sb,ab,p=evaluator(b.event,loop,Series(lo,1,count))
    lower,upper=1,count-1
    for x,y,n,m in zip(a.region.access.offsets,b.region.access.offsets,a.region.access.extents,b.region.access.extents):
        x,y=sa(x),sb(y)
        n,m=integer(sa(n)),integer(sb(m))
        if n is None or m is None:raise DomainPending('local_affine_extent_pending')
        x0=aa.simplify(t.stmt_functor.substitute(x,{q:t.IntImm('int32',0)}))
        y0=ab.simplify(t.stmt_functor.substitute(y,{p:t.IntImm('int32',0)}))
        dx=integer(aa.simplify(t.stmt_functor.substitute(x,{q:t.IntImm('int32',1)})-x0))
        dy=integer(ab.simplify(t.stmt_functor.substitute(y,{p:t.IntImm('int32',1)})-y0))
        offset=integer(aa.simplify(y0-x0))
        if dx is None or dy!=dx or offset is None or not aa.can_prove(x==x0+dx*q) or not ab.can_prove(y==y0+dy*p):
            raise DomainPending('local_affine_inverse_pending')
        low,high=1-m-offset,n-1-offset
        if dx==0:
            if not low<=0<=high:return None
        elif dx>0:
            lower=max(lower,-((-low)//dx));upper=min(upper,high//dx)
        else:
            lower=max(lower,-((-high)//dx));upper=min(upper,low//dx)
    return (lower,upper) if lower<=upper else None


def periodic(record,period,rounds):
    from tilelang import tvm
    t=tvm.tirx
    loop=rounds[record.event.loop_refs[0]]
    simplify,analyzer,q=evaluator(record.event,loop,Series(integer(loop.minimum),1,integer(loop.extent)))
    for x in (*record.region.access.offsets,*record.region.access.extents):
        x=simplify(x)
        if isinstance(x,t.PrimExpr) and not analyzer.can_prove(
                t.stmt_functor.substitute(x,{q:q+period})==x):
            return False
    return True


def analyze(events,rounds,edges):
    state=defaultdict(list)
    findings,assumptions,relations=[],[],[]
    domains={}
    address_domains={}
    def domain(e):
        key=(e.event_id,e.participants.frame,e.participants.box)
        if key not in domains:
            domains[key]=data_occurrences(e,rounds,assumptions)
        return domains[key]
    def address_domain(record):
        key=(record.event.event_id,id(record.region.access),
             record.event.participants.frame,record.event.participants.box)
        if key not in address_domains:
            a=record.region.access
            address_domains[key]=data_occurrences(record.event,rounds,assumptions,(*a.offsets,*a.extents))
        return address_domains[key]
    def emit(a,b,distance=0):
        if not record_overlap(a,b) or not overlap(a.region,b.region):
            return
        if a.mode==b.mode=='read' or (a.event.endpoint_ref==b.event.endpoint_ref and distance==0):
            return
        if a.completion_events or b.completion_events:
            assumptions.append((a.event.endpoint_ref,b.event.endpoint_ref,
                                'tile_copy_access_all_participants_assumed'))
        # Logical ALL-of completion sets avoid inventing a shared issue event.
        for source in a.completion_events or (a.event,):
            for target in b.completion_events or (b.event,):
                emit_pair(replace(a,event=source),replace(b,event=target),distance)

    def emit_pair(a,b,distance):
        reason=('RAW' if a.mode=='write' and b.mode=='read' else 'WAR' if a.mode=='read' else 'WAW')
        if a.region.bounds is None or b.region.bounds is None or a.region.view!=b.region.view:
            assumptions.append((a.event.event_id,b.event.event_id,'role_local_address_overlap_assumed'))
        left=a.event.loop_refs[0] if a.event.loop_refs else None
        right=b.event.loop_refs[0] if b.event.loop_refs else None
        if left!=right:
            if distance:
                return
            edges.add(a.event.event_id,b.event.event_id,kind='local_'+reason,
                      evidence='finite role-local storage frontier')
            return
        if distance and (a.region.round_dependent or b.region.round_dependent):
            try:
                interval=affine_distance(a,b,rounds)
                if interval is not None:
                    for source in domain(a.event):
                        for target in domain(b.event):
                            for match in predecessors(source.coordinates,target.coordinates,*interval):
                                relations.append(mapped(source,target,match,'local_'+reason,'done','start'))
                return
            except DomainPending:
                pass
            try:
                period=_period((*a.region.access.offsets,*b.region.access.offsets))
                if not periodic(a,period,rounds) or not periodic(b,period,rounds):
                    raise DomainPending('local_round_address_inverse_pending')
                for source in address_domain(a):
                    n=len(source.values)//2
                    left=replace(a.region,bounds=tuple((x,x+y) for x,y in zip(source.values[:n],source.values[n:])))
                    for target in address_domain(b):
                        n=len(target.values)//2
                        right=replace(b.region,bounds=tuple((x,x+y) for x,y in zip(target.values[:n],target.values[n:])))
                        if not overlap(left,right):continue
                        for match in predecessors(source.coordinates,target.coordinates):
                            relations.append(mapped(source,target,match,'local_'+reason,'done','start'))
            except DomainPending as exc:
                # The source/target events and their positive cross-round
                # direction are already established here. Missing inner
                # coordinates prevent an exact address inverse, but do not
                # invalidate the possible overlap.
                decision=decide_dependency(PositiveDistance(str(exc),'one'))
                try:
                    for source in domain(a.event):
                        for target in domain(b.event):
                            for match in predecessors(source.coordinates,target.coordinates,
                                                      decision.distance,decision.distance):
                                relations.append(mapped(source,target,match,'local_'+reason,'done','start'))
                    assumptions.append((a.event.event_id,b.event.event_id,
                        decision.rule_id,decision.reason,'address_overlap_possible'))
                except DomainPending as domain_exc:
                    findings.append((b.event.event_id,str(domain_exc)))
            return
        try:
            for source in domain(a.event):
                for target in domain(b.event):
                    matched=predecessors(source.coordinates,target.coordinates) if distance else (
                        (m,) if (m:=equal_values(source.coordinates,target.coordinates)) else ())
                    for match in matched:
                        relations.append(mapped(source,target,match,'local_'+reason,'done','start'))
        except DomainPending as exc:
            findings.append((b.event.event_id,str(exc)))
    def definitely_replaces(a,b):
        if not covers(a.region,b.region):return False
        pa,pb=record_domain(a),record_domain(b)
        if pa.frame!=pb.frame or not all(x<=u and v<=y for (x,y),(u,v) in zip(pa.box.bounds,pb.box.bounds)):
            return False
        # Different loop scopes have finite selectors, not interchangeable
        # predicates. Retain alternative versions for those boundaries.
        if a.event.loop_refs!=b.event.loop_refs:return False
        try:
            return all(sum(m[0].count for x in domain(a.event)
                if (m:=equal_values(y.coordinates,x.coordinates)) is not None)==y.coordinates.count
                for y in domain(b.event))
        except DomainPending:
            return False
    # Expression operands execute before their owning write/call. This is a
    # local expression order only, never a serialization of thread groups.
    node_groups=[]
    for e in events:
        if e.disposition!='active':continue
        key=e.source.node_ref
        if not node_groups or node_groups[-1][0]!=key:node_groups.append((key,[]))
        node_groups[-1][1].append(e)
    ordered=[e for _,group in node_groups for e in sorted(group,key=lambda e:-len(e.operation.site.expression_path))]
    copy_groups=defaultdict(list)
    for e in ordered:
        if e.partition_kind=='tile_copy_participant':
            copy_groups[e.endpoint_ref].append(e)
    # Visit the declared copy accesses once, then publish their complete set.
    ordered=[e for e in ordered if e.endpoint_ref not in copy_groups or
             e is copy_groups[e.endpoint_ref][0]]
    chunks=[]
    for e in ordered:
        loop=e.loop_refs[0] if e.loop_refs else None
        if not chunks or chunks[-1][0]!=loop:chunks.append((loop,[]))
        chunks[-1][1].append(e)
    for loop,chunk in chunks:
        exposed=[]
        internal=defaultdict(list)
        for e in chunk:
            if e.endpoint_ref in copy_groups:
                # Evaluate the declared tile region on its original domain,
                # not on the first shard's narrower tx interval.
                e=replace(e,participants=e.operation.participants)
            for access in getattr(e.operation.site,'accesses',()):
                if access.buffer is None or access.storage_ref is None:
                    findings.append((e.event_id,'local_access_storage_unavailable'));continue
                if access.mode=='intent':continue
                if access.mode not in ('read','write','read_write','readwrite','conditional_read_write'):
                    findings.append((e.event_id,'local_access_effect_unavailable'));continue
                try:r=region(e,access,rounds)
                except DomainPending as exc:
                    findings.append((e.event_id,str(exc)));continue
                modes=('read','write') if access.mode in ('read_write','readwrite','conditional_read_write') else (access.mode,)
                if access.effects:
                    effect_loop=rounds.get(e.loop_refs[0]) if e.loop_refs else None
                    simplify,_,_=evaluator(e,effect_loop,Series(integer(effect_loop.minimum) if effect_loop else 0,1,max(integer(effect_loop.extent) or 1,1) if effect_loop else 1))
                    modes=[]
                    for effect in access.effects:
                        value=integer(simplify(effect.selector)) if effect.selector is not None else int(effect.polarity)
                        if value is None:
                            assumptions.append((e.event_id,access.operand,'conditional_access_effect_assumed'))
                        if value is None or bool(value)==effect.polarity:modes.append(effect.mode)
                for mode in modes:
                    record=Record(e,r,mode,tuple(copy_groups.get(e.endpoint_ref,())))
                    if loop is not None and not any(definitely_replaces(p,record) for p in internal[r.storage]):
                        exposed.append(record)
                    for previous in state[r.storage]:emit(previous,record)
                    if mode=='write':
                        state[r.storage]=[p for p in state[r.storage] if not definitely_replaces(record,p)]
                        internal[r.storage].append(record)
                    state[r.storage].append(record)
        if loop is not None:
            for entry in exposed:
                for previous in state[entry.region.storage]:
                    if previous.event.loop_refs==(loop,):emit(previous,entry,1)
    return tuple(dict.fromkeys(relations)),tuple(dict.fromkeys(findings)),tuple(dict.fromkeys(assumptions))
