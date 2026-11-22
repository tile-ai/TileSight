"""Project sync arrival/release phases into ordinary start/done graph edges."""
from .series import intersection
from .graph_series import coordinate,singleton
from .handoffs import identity,compose
from .normalize import Pending
from ..facts import integer
from .domains import matches_endpoint


def split_named_arrivals(prepared,graph):
    waits={p['event_ref'] for p in prepared.protocol_inputs
           if p['mechanism']=='named_barrier' and p['action']=='rendezvous'}
    for ref,view in list(graph.views.items()):
        if view['source_event_ref'] not in waits:continue
        arrival=ref+'/arrival'
        graph.views[arrival]=dict(view,internal_kind='named_barrier_arrival',work_owner=False,
                                 execution_view_ref=ref)
        graph.entry_aliases[ref]=arrival
        graph.views[ref]=dict(view,entry_domain_ref=arrival)
        domain=coordinate(view,view['coordinates'])
        graph.add(arrival,ref,domain,domain,'own_barrier_arrival',phase='start',target_release=True)


def named_edges(facts,prepared,graph,events,result):
    graph.requirements.extend(result['requirements'])
    for row in result['relations']:
        sources=[r for r in events if graph.views[r]['source_event_ref']==row['source']
                 and matches_endpoint(graph.views[r],row,'source')]
        targets=[r for r in events if graph.views[r]['source_event_ref']==row['target']
                 and matches_endpoint(graph.views[r],row,'target')]
        for a in sources:
            for b in targets:
                try:
                    hit=compose(identity(graph.views[a]),row)
                    hit=compose(hit,identity(graph.views[b])) if hit else None
                except Pending as exc:graph.require(str(exc),row['target']);continue
                if hit:
                    graph.add(graph.entry_aliases.get(a,a),b,hit['source_coordinates'],hit['target_coordinates'],
                        'named_barrier_release',phase='start',target_release=True,
                        proof=dict(identity=row['identity'],generations=row['generations']))
    # Publish synchronous accesses at arrival, not at the blocking sync's
    # release. Async submissions still require their explicit queue wait.
    contributors={r['event_ref'] for r in prepared.protocol_inputs if r['mechanism']=='named_barrier'}
    completed_waits={r['event_ref'] for r in prepared.protocol_inputs if r['action'] in ('wait','rendezvous')}
    for ref,event in events.items():
        if event.event_id not in graph.views:continue
        view=graph.views[ref]
        if view['source_event_ref'] not in contributors:continue
        for prior,pe in events.items():
            pv=graph.views[prior]
            if (pv['order']>=view['order'] or not facts.actor_covers(event,pe)
                    or pe.completion not in ('synchronous','immediate') and pv['source_event_ref'] not in completed_waits):continue
            if pv['section_ref']==view['section_ref']:
                if hit:=intersection(pv['coordinates'],view['coordinates']):
                    graph.add(prior,ref,coordinate(pv,hit),coordinate(view,hit),'named_arrival_visibility')
            else:
                source=coordinate(pv,pv['coordinates']);target=singleton(view)
                graph.add(prior,ref,source,dict(target,step=0,count=source['count']),'named_entry_visibility')


def operand_fences(facts,prepared,graph,events):
    """Compiler register constraints order uses; they never retire async work."""
    records={p['event_ref'] for p in prepared.protocol_inputs if p['mechanism']=='register_fence'}
    evidence=[]
    for ref,event in events.items():
        if graph.views[ref]['source_event_ref'] not in records:continue
        op=facts.m.operations[event.operation_ref];args=op.operands
        if len(args)!=4:
            graph.require('ws_operand_fence_arguments_unresolved',event.operation_ref);continue
        expr=facts.m.expressions[args[1].expr_ref]
        storage=next((key for key,s in facts.m.storages.items() if s['symbol_ref']==expr.symbol_ref),None)
        offset,size=(integer(p.resolved_value.value) if p.resolved_value.state=='known' else None for p in args[2:])
        dtype=args[0].resolved_value
        if (storage is None or not facts.m.storages[storage]['scope'].startswith('local')
                or offset is None or size is None or offset<0 or size<=0 or dtype.state!='known'
                or str(dtype.value).strip('"')!=facts.m.storages[storage]['dtype']):
            graph.require('ws_operand_fence_binding_unresolved',event.operation_ref);continue
        view=graph.views[ref]
        evidence.append(dict(domain_ref=ref,storage_ref=storage,offset=offset,extent=size,
            interpretation='compiler_register_constraint',async_completion=False))
        for peer,pe in events.items():
            pv=graph.views[peer]
            if (peer==ref or pv['section_ref']!=view['section_ref'] or not facts.actor_covers(event,pe)
                    or not any(a.storage_ref==storage for a in pe.accesses)):continue
            hit=intersection(pv['coordinates'],view['coordinates'])
            if not hit:continue
            if pv['order']<view['order']:
                # Launch ordering applies to async producers; only a queue wait
                # can establish their completion before subsequent register use.
                graph.add(peer,ref,coordinate(pv,hit),coordinate(view,hit),'operand_fence_order',phase='start')
            else:
                graph.add(ref,peer,coordinate(view,hit),coordinate(pv,hit),'operand_fence_order',phase='start')
    return evidence


def issue_fences(facts,prepared,graph,events):
    """WGMMA register ordering, not a group commit or completion witness."""
    records={p['event_ref'] for p in prepared.protocol_inputs if p['mechanism']=='wgmma_issue_fence'}
    submissions={p['event_ref'] for p in prepared.protocol_inputs
                 if p['mechanism']=='wgmma_group' and p['action']=='submit'}
    evidence=[]
    for ref,event in events.items():
        view=graph.views[ref]
        if view['source_event_ref'] not in records:continue
        if facts.m.operations[event.operation_ref].operands:
            graph.require('ws_issue_fence_arguments_unresolved',event.operation_ref);continue
        evidence.append(dict(domain_ref=ref,interpretation='wgmma_register_order',
                             async_completion=False,rendezvous=False))
        for peer,pe in events.items():
            pv=graph.views[peer]
            if peer==ref or not facts.actor_covers(event,pe):continue
            before=pv['order']<view['order']
            if before:
                if not any(facts.m.storages[a.storage_ref]['scope'].startswith('local')
                           for a in pe.accesses):continue
                phase='done' if pe.completion in ('synchronous','immediate') else 'start'
            else:
                if pv['source_event_ref'] not in submissions:continue
                phase='start'
            left,right=(pv,view) if before else (view,pv)
            source,target=(peer,ref) if before else (ref,peer)
            if left['section_ref']==right['section_ref']:
                hit=intersection(left['coordinates'],right['coordinates'])
                if not hit:continue
                a,b=coordinate(left,hit),coordinate(right,hit)
            else:
                a=coordinate(left,left['coordinates'])
                b=dict(singleton(right),step=0,count=a['count'])
            graph.add(source,target,a,b,'wgmma_issue_fence_order',phase=phase,
                      proof=dict(fence=ref,async_completion=False))
    return evidence


def proxy_fences(facts,prepared,graph,events):
    """Order shared accesses across proxies, without retiring async work.

    TileLang lowers its zero-argument builtin to fence.proxy.async.shared::cta.
    The scope is memory scope, not a rendezvous of all CTA threads. Other
    issuers still need their own fence and a separate synchronization edge.
    """
    from ..proxy_fence import phase as proxy_phase
    records={p['event_ref'] for p in prepared.protocol_inputs if p['mechanism']=='async_proxy'}
    evidence=[]
    for ref,event in events.items():
        view=graph.views[ref]
        if view['source_event_ref'] not in records:continue
        if facts.m.operations[event.operation_ref].operands:
            graph.require('ws_proxy_fence_arguments_unresolved',event.operation_ref);continue
        evidence.append(dict(domain_ref=ref,memory_scope='shared::cta',
            interpretation='generic_async_proxy_order',async_completion=False,rendezvous=False))
        for peer,pe in events.items():
            pv=graph.views[peer]
            if peer==ref:continue
            before=pv['order']<view['order']
            phase=proxy_phase(facts,event,pe,before=before)
            if phase is None:continue
            left,right=(pv,view) if before else (view,pv)
            source,target=(peer,ref) if before else (ref,peer)
            if left['section_ref']==right['section_ref']:
                hit=intersection(left['coordinates'],right['coordinates'])
                if not hit:continue
                a,b=coordinate(left,hit),coordinate(right,hit)
            else:
                # Regions on either side are sequential; retain finite endpoint
                # coordinates rather than expanding a loop or inventing a round.
                a=coordinate(left,left['coordinates'])
                b=dict(singleton(right),step=0,count=a['count'])
            # An async issue before a fence has launch order only. Its wait or
            # barrier supplies completion; the fence must never manufacture it.
            graph.add(source,target,a,b,'proxy_fence_order',phase=phase,
                      proof=dict(fence=ref,memory_scope='shared::cta',async_completion=False))
    return evidence
