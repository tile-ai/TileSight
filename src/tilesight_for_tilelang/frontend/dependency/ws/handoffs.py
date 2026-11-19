"""Lift established protocol releases to matching memory occurrences.

No actor direction follows from address aliasing. Only a closed barrier release
and its actor-local pre/post operations can establish a cross-role handoff.
"""
from .series import intersection
from .normalize import variables, simplify, Pending
from .memory import edge, order_key, section_ref
from .domains import matches_endpoint


def compose(left,right):
    """Join paired occurrence maps. A constant endpoint broadcasts once."""
    a,b=left['source_coordinates'],left['target_coordinates']
    c,d=right['source_coordinates'],right['target_coordinates']
    def select(row,first,step,count):
        return dict(row,first=row['first']+first*row['step'],step=step*row['step'],count=count)
    if b['step']==0 or c['step']==0:
        if b['step']==c['step']==0:
            if b['first']!=c['first']:return None
            if b['count']>1 and c['count']>1:raise Pending('ws_handoff_cartesian_domain_pending')
            n=max(b['count'],c['count'])
            x=select(a,0,1 if b['count']>1 else 0,n)
            y=select(d,0,1 if c['count']>1 else 0,n)
        elif b['step']==0:
            delta=b['first']-c['first'];i=delta//c['step']
            if delta%c['step'] or not 0<=i<c['count']:return None
            x=a;y=select(d,i,0,b['count'])
        else:
            delta=c['first']-b['first'];i=delta//b['step']
            if delta%b['step'] or not 0<=i<b['count']:return None
            x=select(a,i,0,c['count']);y=d
    else:
        match=intersection(b,c)
        if not match:return None
        x=select(a,(match['first']-b['first'])//b['step'],match['step']//b['step'],match['count'])
        y=select(d,(match['first']-c['first'])//c['step'],match['step']//c['step'],match['count'])
    return dict(source_coordinates=x,target_coordinates=y)


def identity(view):
    domain=dict(view['coordinates'],kind='iteration' if view['loop_ref'] else 'once')
    if view['loop_ref'] is None:domain['step']=0
    return dict(source_coordinates=domain,target_coordinates=domain)


def mapped_disjoint(facts,prepared,a,b,views,events,mapping):
    geometry=facts.regions
    status,_=geometry.relation_domain(a,b,events)
    if status=='empty':return True
    if status=='unknown' or a.view_ref!=b.view_ref:return False
    pa,pb=geometry.project(a,events[a.event_ref]),geometry.project(b,events[b.event_ref])
    if not pa.frame_basis or not pb.frame_basis:return False
    t=facts.t;q=t.Var('ws_handoff_ordinal','int64');analyzer=facts.q.tvm.arith.Analyzer()
    analyzer.bind(q,facts.q.tvm.ir.Range(0,mapping['source_coordinates']['count']))
    def substitute(access,side,expr):
        view=views[access.event_ref];coords=mapping[side+'_coordinates'];rename={}
        if view['loop_ref']:
            axis=prepared.loops[view['loop_ref']]['axis'];main=facts.m.symbol_objects[axis['axis_id']]
            rename[main]=t.Cast(str(main.dtype),coords['first']+q*coords['step'])
        context=facts.m.contexts[events[access.event_ref].context_ref]
        axes={facts.m.symbol_objects[x['axis_id']]:x for x in context.axes}
        for var in variables(facts,expr)-set(rename):
            other=t.Var(var.name+'_'+side,str(var.dtype));rename[var]=other
            axis=axes.get(var)
            if axis:
                from ..facts import integer
                lo,n=integer(axis['lower'].value),integer(axis['extent'].value)
                if lo is not None and n is not None and n>0 and axis.get('step',1)==1:
                    analyzer.bind(other,facts.q.tvm.ir.Range(lo,n))
        return t.stmt_functor.substitute(expr,rename)
    for i,(x,n,y,m) in enumerate(zip(a.offsets,a.extents,b.offsets,b.extents)):
        if any('coordinate_overflow_unproven' in r or 'coordinate_dtype_unresolved' in r
               for dim in (pa.dimensions[i],pb.dimensions[i]) for r in dim.reasons):continue
        terms=(x,n,y,m)
        if any(not hasattr(v,'dtype') or 'x' in str(v.dtype) for v in terms):continue
        unsafe=[]
        for expr in terms:
            t.stmt_functor.post_order_visit(expr,lambda node:unsafe.append(node)
                if type(node).__name__=='BufferLoad' or (type(node).__name__=='Call'
                    and getattr(node.op,'name','').split('.')[-1] not in ('bitwise_and','bitwise_or','bitwise_xor')) else None)
        if unsafe:continue
        xx,nn,yy,mm=[simplify(facts,analyzer,substitute(a if j<2 else b,'source' if j<2 else 'target',v))
                      for j,v in enumerate(terms)]
        bounds=[analyzer.const_int_bound(v) for v in (xx,nn,yy,mm)]
        if any(v.min_value<-(1<<63) or v.max_value>=(1<<63) for v in bounds):continue
        if bounds[1].min_value<0 or bounds[3].min_value<0:continue
        if bounds[0].max_value+bounds[1].max_value>=(1<<63) or bounds[2].max_value+bounds[3].max_value>=(1<<63):continue
        xx,nn,yy,mm=[t.Cast('int64',v) for v in (xx,nn,yy,mm)]
        if analyzer.can_prove(t.Or(xx+nn<=yy,yy+mm<=xx)):return True
    return False


def analyze(facts,prepared,views,events):
    relations=[];proofs=[];requirements=[]
    def join(left,right):
        try:return compose(left,right)
        except Pending as exc:
            row=dict(code=str(exc),owner=prepared.source_node_ref,protocol_kind=protocol_kind,protocol_relation_index=index)
            if row not in requirements:requirements.append(row)
            return None
    queue=[r for s in prepared.queue_analysis.get('strands',()) for r in s['relations']
           if r['reason']=='async_wait_complete']
    def same_section(view,eid):
        chain=prepared.event_placements[eid]['loop_refs']
        return view['loop_ref']==(chain[0] if chain else None) and view['section_ref']==section_ref(prepared,eid)

    def before(view,eid,bindings=None):
        bindings = view['inner_bindings'] if bindings is None else bindings
        return same_section(view,eid) and view['order']<order_key(facts,prepared,prepared.events[eid],dict(bindings))

    protocols=[(kind,i,r) for kind,result in (('mbarrier',prepared.protocol_analysis),('named',prepared.named_analysis))
               for i,r in enumerate(result.get('relations',()))]
    for protocol_kind,index,protocol in protocols:
        src,dst=protocol['source'],protocol['target']
        if src not in prepared.events or dst not in prepared.events:continue
        # Only a closed protocol supplies direction. The arrival's issuer does
        # not automatically publish another actor's unrelated memory effects.
        left=[];right=[]
        for ref,view in views.items():
            event=events[ref];eid=view['source_event_ref']
            covers=facts.actor_covers(prepared.events[src],event)
            if eid==src and matches_endpoint(view,protocol,'source'):
                if hit:=join(identity(view),protocol):left.append((ref,hit,'direct_completion'))
            elif covers and before(view,src,protocol.get('source_inner_bindings')):
                if event.completion in ('synchronous','immediate'):
                    if hit:=join(identity(view),protocol):left.append((ref,hit,'actor_arrival_order'))
                else:
                    for release in queue:
                        if release['source']!=eid or not matches_endpoint(view,release,'source'):continue
                        w=release['target'];wv=dict(view,loop_ref=release['target_loop_ref'],inner_bindings=(),
                                                  section_ref=section_ref(prepared,w))
                        wv['inner_bindings']=release.get('target_inner_bindings',view['inner_bindings'])
                        wv['order']=order_key(facts,prepared,prepared.events[w],dict(wv['inner_bindings']))
                        if not before(wv,src,protocol.get('source_inner_bindings')):continue
                        if mapped:=join(release,protocol):
                            if hit:=join(identity(view),mapped):left.append((ref,hit,'queue_completion_before_arrival'))
            if (eid!=dst and same_section(view,dst)
                    and view['order']>order_key(facts,prepared,prepared.events[dst],
                        dict(protocol.get('target_inner_bindings',view['inner_bindings'])))
                    and facts.actor_covers(prepared.events[dst],event)):
                right.append(ref)
        for l,mapping,basis in left:
            for r in right:
                if facts.actor_overlap(events[l],events[r]) is True:continue
                hit=join(mapping,identity(views[r]))
                if not hit:continue
                for a in events[l].accesses:
                    for b in events[r].accesses:
                        if a.mode==b.mode=='read':continue
                        if a.scope.startswith('local') or b.scope.startswith('local'):continue
                        if mapped_disjoint(facts,prepared,a,b,views,events,hit):continue
                        kind='RAW' if a.mode=='write' and b.mode=='read' else 'WAR' if a.mode=='read' else 'WAW'
                        relations.append(edge(a,b,kind,views,hit['source_coordinates'],hit['target_coordinates'],
                            ('possible_address_overlap',),proof='barrier_handoff'))
                        proofs.append(dict(relation_index=len(relations)-1,protocol_kind=protocol_kind,
                                           protocol_relation_index=index,source_basis=basis))
    # TMA's arrival credit and transaction completion can prove the same data
    # edge. Keep both proof references, but only one scheduling relation.
    unique=[];keys={};remap={}
    for i,row in enumerate(relations):
        def domain(side):
            d=row[side+'_coordinates']
            return (d['kind'],d['first'],d['step'] if d['count']>1 else 0,d['count'])
        key=(row['source_access_ref'],row['target_access_ref'],row['reason'],domain('source'),domain('target'),row['assumptions'])
        if key not in keys:keys[key]=len(unique);unique.append(row)
        remap[i]=keys[key]
    for proof in proofs:proof['relation_index']=remap[proof['relation_index']]
    return dict(relations=unique,proofs=proofs,requirements=requirements)
