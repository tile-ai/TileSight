"""Assemble an auditable WS dependency graph from S6 solver products.

The graph keeps role axes and finite endpoints. It is not a backend periodic
projection: graph construction never substitutes a guessed common loop axis.
"""
from dataclasses import replace
from ..synchronization import storage_rendezvous
from .memory import prepare_views
from .execution import Graph,cells,partition_thread_events,ordered_sections,issue,values
from .graph_series import coordinate,singleton,subtract
from .handoffs import identity,compose
from .normalize import Pending


def cross_sections(facts,prepared,graph,events,actor_cells):
    boundaries={b['section_ref']:b for b in prepared.memory_analysis['boundaries']}
    for cell in actor_cells:
        selected={};writes=[];reads=[]
        for ref in cell['domain_refs']:
            selected.setdefault(graph.views[ref].get('parent_domain_ref',ref),[]).append(ref)
        for refs in ordered_sections(graph,cell):
            section=graph.views[refs[0]]['section_ref'];boundary=boundaries.get(section)
            if boundary is None:continue
            regions=boundary['regions']
            def local(kind):
                return [replace(a,event_ref=r) for a in regions[kind] for r in selected.get(a.event_ref,())]
            for kind,sources,targets in (('RAW',writes,local('incoming_reads')),
                                        ('WAR',reads,local('first_writes')),('WAW',writes,local('first_writes'))):
                for a in sources:
                    for b in targets:
                        status,_=facts.compare(a,b,events)
                        if status=='disjoint':continue
                        va,vb=graph.views[a.event_ref],graph.views[b.event_ref]
                        # Complete the source section's possibly touching
                        # occurrences before the first target occurrence. This
                        # bounded hull policy does not evaluate loop exit data.
                        source=coordinate(va,va['coordinates']);target=singleton(vb)
                        target=dict(target,step=0,count=source['count'])
                        graph.add(a.event_ref,b.event_ref,source,target,'section_'+kind,
                            assumptions=('cross_section_access_hull',*(() if status=='overlap' else ('possible_address_overlap',))),
                            proof=dict(source_access=a.access_id,target_access=b.access_id))
            writes.extend(local('outgoing_writes'));reads.extend(local('outstanding_reads'))


def synchronization(facts,prepared,graph,events):
    named={p['event_ref'] for p in prepared.protocol_inputs if p['mechanism']=='named_barrier'}
    for ref,event in events.items():
        if graph.views[ref]['source_event_ref'] in named:continue
        op=facts.m.operations[event.operation_ref]
        if op.semantics['opcode'] not in ('tirx.tvm_storage_sync','tir.tvm_storage_sync'):continue
        supported,reason=storage_rendezvous(facts,event,op)
        if not supported:
            graph.require(reason,event.operation_ref);continue
        v=graph.views[ref]
        for prior,pe in events.items():
            pv=graph.views[prior]
            if (pv['section_ref']!=v['section_ref'] or pv['order']>=v['order']
                    or pe.completion not in ('synchronous','immediate')
                    or not facts.actor_covers(event,pe)):continue
            from .series import intersection
            if hit:=intersection(pv['coordinates'],v['coordinates']):
                graph.add(prior,ref,coordinate(pv,hit),coordinate(v,hit),'rendezvous_arrival')


def boundary_domains(graph):
    incoming={ref:[v['coordinates']] for ref,v in graph.views.items()}
    for row in graph.rows.values():
        domain=row['target_coordinates'];ref=row['target_domain_ref']
        cover=dict(first=domain['first'],step=domain['step'] or 1,count=domain['count'] if domain['step'] else 1)
        incoming[ref]=[p for old in incoming[ref] for p in subtract(old,cover)]
    return dict(entry_domains=tuple(dict(domain_ref=r,coordinates=coordinate(graph.views[r],p))
        for r,pieces in incoming.items() for p in pieces),
        exit_obligations=tuple(dict(domain_ref=r,event='done',coordinates=coordinate(v,v['coordinates']))
                               for r,v in graph.views.items()),
        external_values=tuple(graph.external_values),completion_policy='all_retained_occurrences_complete')


def local_arrival_completion(facts, graph, events, data, protocol, proof):
    """Keep actor-local release evidence independent of downstream wait extent.

    A handoff selects the memory source, but does not delimit its local order
    before arrival. Recheck that order on the prepared execution views, including
    the final arrival even when no following iteration waits for it. Async
    completion still uses its queue proof and must not enter this rule.
    """
    from .domains import matches_endpoint
    from .series import intersection
    if proof['source_basis'] != 'actor_arrival_order':
        return False
    sources = [(ref, view) for ref, view in graph.views.items()
               if view['source_event_ref'] == data['source']
               and view.get('parent_domain_ref', ref) == data['source_domain_ref']
               and not view.get('internal_kind')]
    arrivals = [(ref, view) for ref, view in graph.views.items()
                if view['source_event_ref'] == protocol['source']
                and not view.get('internal_kind')
                and matches_endpoint(view, protocol, 'source')]
    added = False
    for source, sv in sources:
        for arrival, av in arrivals:
            if (sv['loop_ref'] != av['loop_ref'] or sv['section_ref'] != av['section_ref']
                    or sv['order'] >= av['order']
                    or events[source].completion not in ('synchronous', 'immediate')
                    or not facts.actor_covers(events[arrival], events[source])):
                continue
            if hit := intersection(sv['coordinates'], av['coordinates']):
                graph.add(source, arrival, coordinate(sv, hit), coordinate(av, hit),
                    'handoff_arrival', proof=dict(kind='handoff', **proof,
                        applicability='source_and_arrival_occurrences'))
                added = True
    return added


def analyze(facts,prepared):
    views,events,requirements,pending_sources=prepare_views(facts,prepared,include_all=True)
    from ..election import split_events, phase as election_phase
    events,origins,unresolved_elections=split_events(facts,events)
    views={ref:dict(views[origin],parent_domain_ref=views[origin].get('parent_domain_ref',origin))
           for ref,origin in origins.items()}
    graph=Graph(prepared,views,pending_sources);graph.requirements.extend(requirements)
    for ref in unresolved_elections:
        graph.require('election_participants_unresolved',events[ref].operation_ref)
    actor_cells=cells(facts,prepared,graph,events)
    events,actor_cells=partition_thread_events(facts,graph,events,actor_cells)
    from .sync_graph import split_named_arrivals,named_edges,operand_fences,proxy_fences,issue_fences
    named=prepared.named_analysis
    split_named_arrivals(prepared,graph)
    from .cp_async import lower as lower_cp_async
    deferred_arrivals=lower_cp_async(facts,prepared,graph,events)
    try:issue(facts,prepared,graph,events,actor_cells)
    except Pending as exc:graph.require(str(exc),prepared.source_node_ref)
    values(facts,prepared,graph,events)
    for ref,event in events.items():
        if not facts.m.operations[event.operation_ref].semantics.get('thread_election'):continue
        view=graph.views[ref]
        for peer,pe in events.items():
            pv=graph.views[peer]
            if peer==ref or pv['section_ref']!=view['section_ref']:continue
            before=pv['order']<view['order']
            phase=election_phase(facts,event,pe,before=before)
            if phase is None:continue
            from .series import intersection
            if hit:=intersection(pv['coordinates'],view['coordinates']):
                a,b=(peer,ref) if before else (ref,peer)
                graph.add(a,b,coordinate(graph.views[a],hit),coordinate(graph.views[b],hit),
                    'election_arrival' if before else 'election_release',phase=phase,
                    proof=dict(kind='execution_rendezvous',membermask=0xffffffff,
                               shared_visible=False))
    for i,row in enumerate(prepared.protocol_analysis.get('relations',())):
        graph.import_relation(row,row['reason'],dict(kind='barrier',relation_index=i))
    for i,strand in enumerate(prepared.queue_analysis.get('strands',())):
        for j,row in enumerate(strand['relations']):
            graph.import_relation(row,row['reason'],dict(kind='queue',strand_index=i,relation_index=j))
        for j,row in enumerate(strand.get('read_completions',())):
            graph.import_relation(row,row['reason'],dict(kind='queue',strand_index=i,
                read_relation_index=j,completion_scope='source_read'))
    memory=prepared.memory_analysis
    for kind in ('local_relations','handoff_relations'):
        for i,row in enumerate(memory[kind]):graph.import_relation(row,row['reason'],dict(kind=kind,relation_index=i))
    # Publish the source completion facts used by the handoff proof, rather
    # than leaving an implicit assumption between data and protocol graphs.
    for proof in memory['handoff_proofs']:
        data=memory['handoff_relations'][proof['relation_index']]
        family=prepared.named_analysis if proof.get('protocol_kind')=='named' else prepared.protocol_analysis
        protocol=family['relations'][proof['protocol_relation_index']]
        if local_arrival_completion(facts,graph,events,data,protocol,proof):
            continue
        reverse=dict(source_coordinates=protocol['target_coordinates'],target_coordinates=protocol['source_coordinates'])
        try:hit=compose(data,reverse)
        except Pending as exc:graph.require(str(exc),data['source']);continue
        if hit:
            row=dict(data,**hit,target=protocol['source'],target_loop_ref=protocol['source_loop_ref'])
            if 'source_inner_bindings' in protocol:
                row['target_inner_bindings']=protocol['source_inner_bindings']
            row.pop('target_domain_ref',None)
            graph.import_relation(row,'handoff_arrival',dict(kind='handoff',**proof))
    cross_sections(facts,prepared,graph,events,actor_cells)
    synchronization(facts,prepared,graph,events)
    named_edges(facts,prepared,graph,events,named)
    fences=operand_fences(facts,prepared,graph,events)
    proxies=proxy_fences(facts,prepared,graph,events)
    wgmma_fences=issue_fences(facts,prepared,graph,events)
    try:boundary=boundary_domains(graph)
    except Pending as exc:
        graph.require(str(exc),prepared.source_node_ref);boundary={}
    protocol_events={r['event_ref'] for r in prepared.protocol_inputs}
    for eid,event in prepared.events.items():
        if event.completion not in ('synchronous','immediate') and eid not in protocol_events:
            graph.require('ws_completion_not_lowered',eid)
    # Keep the already prepared execution views. The output adapter must not
    # reconstruct participation, addresses or bindings from the original IR.
    domain_events = {}
    for ref, view in graph.views.items():
        event = events.get(ref)
        if event is None and view.get('execution_view_ref'):
            event = events.get(view['execution_view_ref'])
        if event is None:
            graph.require('ws_output_event_view_missing', ref)
            continue
        domain_events[ref] = replace(event, event_id=ref,
            work_profile_refs=event.work_profile_refs if view.get('work_owner', True) else (),
            work_allocation=dict(event.work_allocation, work_owner=view.get('work_owner', True)))
    return dict(schema='frontend-occurrence-graph/v1',domains=graph.views,relations=tuple(graph.rows.values()),
        events=domain_events,
        actor_cells=tuple(actor_cells),boundary=boundary,requirements=graph.requirements,named_barriers=named,
        pending_sources=pending_sources,
        pending_value_relations=tuple(graph.pending_value_relations),
        operand_fences=fences,
        proxy_fences=proxies,
        issue_fences=wgmma_fences,
        deferred_arrivals=deferred_arrivals,
        external_protocol_relations=tuple(r for r in prepared.protocol_analysis.get('relations',())
            if r['source'] not in prepared.events or r['target'] not in prepared.events),
        status='constructed_with_requirements' if graph.requirements else 'constructed',
        main_loop_expansion=False,projection='source_role_axes',
        remaining_checks=('cross_actor_hazard_coverage','periodic_region_projection'))
