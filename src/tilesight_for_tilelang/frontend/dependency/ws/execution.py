"""Actor-local issue and value constraints over compact occurrence domains."""
from collections import defaultdict
from dataclasses import replace
from math import lcm
from ..participation import possible_points
from ..endpoints import source_endpoint
from .series import intersection,last
from .graph_series import subtract,coordinate,singleton
from .normalize import Pending
from .handoffs import compose,identity
from .domains import matches_endpoint


class Graph:
    def __init__(self,prepared,views, pending_sources=()):
        self.prepared,self.views=prepared,views
        self.rows={};self.requirements=[];self.external_values=[]
        self.entry_aliases={}
        self.completion_aliases={}
        self.pending_sources={r['source_event_ref']:r for r in pending_sources}
        self.pending_value_relations=[]

    def require(self,code,owner,**fields):
        row=dict(code=code,owner=owner,**fields)
        if row not in self.requirements:self.requirements.append(row)

    def add(self,source,target,a,b,reason,*,phase='done',assumptions=(),proof=None,target_release=False):
        semantic_phase=phase
        phase,projection=source_endpoint(phase)
        if projection:
            assumptions=(*assumptions,*projection)
            proof=dict(proof or {},semantic_source_event=semantic_phase,
                       scheduling_source_event=phase,completion_scope='source_read')
        if phase=='done':source=self.completion_aliases.get(source,source)
        if not target_release:target=self.entry_aliases.get(target,target)
        if source==target and a['first']==b['first'] and (a['count']==1 or a['step']==b['step']):return
        def token(d):return (d['kind'],d['first'],d['step'] if d['count']>1 else 0,d['count'])
        key=(source,target,phase,token(a),token(b))
        if key not in self.rows:
            x,y=self.views[source],self.views[target]
            self.rows[key]=dict(source=x['source_event_ref'],target=y['source_event_ref'],
                source_domain_ref=source,target_domain_ref=target,source_event=phase,target_event='start',
                source_loop_ref=x['loop_ref'],target_loop_ref=y['loop_ref'],source_coordinates=a,target_coordinates=b,
                reasons=[],assumptions=[],proofs=[])
        row=self.rows[key]
        if reason not in row['reasons']:row['reasons'].append(reason)
        for assumption in (*assumptions,*self.views[source]['assumptions'],*self.views[target]['assumptions']):
            if assumption not in row['assumptions']:row['assumptions'].append(assumption)
        if proof is not None and proof not in row['proofs']:row['proofs'].append(proof)

    def import_relation(self,row,reason,proof):
        left=[r for r,v in self.views.items() if v['source_event_ref']==row['source'] and not v.get('internal_kind')]
        right=[r for r,v in self.views.items() if v['source_event_ref']==row['target'] and not v.get('internal_kind')]
        # Memory evidence has already selected finite inner bindings.
        if 'source_domain_ref' in row:
            left=[r for r in left if self.views[r].get('parent_domain_ref',r)==row['source_domain_ref']]
        if 'target_domain_ref' in row:
            right=[r for r in right if self.views[r].get('parent_domain_ref',r)==row['target_domain_ref']]
        # One source operation may have several finite inner occurrences in
        # a task round. A queue edge selects its exact occurrence, not every
        # domain sharing the source operation ID.
        left=[r for r in left if matches_endpoint(self.views[r],row,'source')]
        right=[r for r in right if matches_endpoint(self.views[r],row,'target')]
        for a in left:
            for b in right:
                if proof.get('kind') in ('local_relations','queue','handoff'):
                    if not set(self.views[a]['actor_cells']) & set(self.views[b]['actor_cells']):continue
                try:
                    hit=compose(identity(self.views[a]),row)
                    hit=compose(hit,identity(self.views[b])) if hit else None
                except Pending as exc:
                    self.require(str(exc),row['target']);continue
                if hit:self.add(a,b,hit['source_coordinates'],hit['target_coordinates'],reason,
                    phase=row.get('source_event','done'),assumptions=row.get('assumptions',()),proof=proof)


def cells(facts,prepared,graph,events):
    domains={};members={}
    for ref,event in events.items():
        points=possible_points(event);key=facts.actor_key(event)
        if points is None and len(key)==3 and key[1]=='points':points=frozenset(map(tuple,key[2]))
        if points is None:
            if not key[0] and (event.participants.value or {}).get('exact_membership_when_active'):points=frozenset({()})
            else:
                graph.require('ws_issue_participants_unresolved',event.operation_ref,
                    consumer='actor_issue_order',domain_ref=ref,needed='physical_thread_points');continue
        token=(tuple(key[0]),points);members[ref]=token;domains[token]=points
    by_frame=defaultdict(list)
    for token in domains:by_frame[token[0]].append(token)
    result=[]
    for frame,tokens in by_frame.items():
        partitions=defaultdict(list)
        for point in set().union(*(domains[t] for t in tokens)):
            signature=tuple(i for i,t in enumerate(tokens) if point in domains[t])
            partitions[signature].append(point)
        for signature,points in partitions.items():
            selected={tokens[i] for i in signature}
            refs=[ref for ref,token in members.items() if token in selected]
            result.append(dict(frame=frame,points=tuple(sorted(points)),domain_refs=tuple(refs)))
    return result


def partition_thread_events(facts,graph,events,actor_cells):
    """Independent scalar instructions have one execution per issuer domain.

    A common source predicate is not a rendezvous between WS roles. Keep its
    source/work identity, but separate graph occurrences for disjoint threads.
    Collective and shared-memory operations are not split here. Bulk queue
    commit/wait controls are per-thread, not rendezvous: each issuer's view
    must keep its own completion, including when a wider domain calls wait.
    """
    views={};output={};refs_by_cell=defaultdict(list)
    for ref,event in events.items():
        members=tuple(i for i,c in enumerate(actor_cells) if ref in c['domain_refs'])
        semantic=facts.m.operations[event.operation_ref].semantics
        protocol=semantic.get('protocol') or {}
        private_queue_control=(protocol.get('mechanism')=='tma_store_group'
                               and protocol.get('action') in ('commit','wait'))
        thread_local=(event.completion in ('synchronous','immediate')
            and semantic.get('kind') in ('compute','address','memory')
            and not semantic.get('tile_family')
            and not semantic.get('collective') and not semantic.get('matrix_instruction')
            and not semantic.get('protocol') and not semantic.get('transfer')
            and all(a.scope.startswith('local') for a in event.accesses))
        participants=event.participants.value or {}
        # Possible election candidates establish issue-order coverage, not
        # simultaneous executions. Splitting that hull would turn one symbolic
        # elected lane into several exact actor subsets and duplicate its work.
        symbolic_selection=bool(participants.get('selection')) and participants.get('exact_points') is None
        split=(thread_local or private_queue_control) and len(members)>1 and not symbolic_selection
        for group in ((i,) for i in members) if split else (members,):
            key=ref+'/actor-domain:'+str(group[0]) if split else ref
            views[key]=dict(graph.views[ref],parent_domain_ref=ref,actor_cells=group)
            if split:
                cell=actor_cells[group[0]];domain=dict(event.participants.value)
                domain.update(exact_points=cell['points'],full_cta_when_active=False)
                # Preserve activation and certainty; this is an execution view,
                # not a fresh workload or participant-count inference.
                domain.pop('count',None)
                output[key]=replace(event,event_id=key,
                    participants=replace(event.participants,value=domain),
                    accesses=tuple(replace(a,event_ref=key) for a in event.accesses))
            else:output[key]=event
            for i in group:refs_by_cell[i].append(key)
    graph.views=views
    return output,[dict(c,domain_refs=tuple(refs_by_cell[i])) for i,c in enumerate(actor_cells)]


def ordered_sections(graph,cell):
    groups=defaultdict(list)
    for ref in cell['domain_refs']:groups[graph.views[ref]['section_ref']].append(ref)
    return sorted((sorted(refs,key=lambda r:graph.views[r]['order']) for refs in groups.values()),
                  key=lambda refs:min(graph.views[r]['order'] for r in refs))


def issue(facts,prepared,graph,events,actor_cells):
    waits={r['event_ref'] for r in prepared.protocol_inputs if r['action'] in ('wait','rendezvous')}
    for cell in actor_cells:
        previous=[]
        for refs in ordered_sections(graph,cell):
            tails=[];heads=[]
            for ref in refs:
                view=graph.views[ref];domain=view['coordinates'];uncovered=[domain];new=[]
                for prior,piece in tails:
                    if hit:=intersection(piece,domain):
                        a,b=graph.views[prior],view
                        graph.add(prior,ref,coordinate(a,hit),coordinate(b,hit),
                            'wait_release' if a['source_event_ref'] in waits else 'issue_order',
                            phase='done' if a['source_event_ref'] in waits else 'start')
                    uncovered=[p for old in uncovered for p in subtract(old,piece)]
                    new.extend((prior,p) for p in subtract(piece,domain))
                heads.extend((ref,p) for p in uncovered)
                tails=new+[(ref,domain)]
            if not heads:continue
            first=min(p['first'] for _,p in heads)
            initial=[(ref,dict(first=first,step=1,count=1)) for ref,p in heads
                     if intersection(p,dict(first=first,step=1,count=1))]
            for a,source in previous:
                for b,target in initial:
                    graph.add(a,b,coordinate(graph.views[a],source),dict(coordinate(graph.views[b],target),step=0,count=source['count']),
                        'section_issue_order',phase='done' if graph.views[a]['source_event_ref'] in waits else 'start')
            if graph.views[refs[0]]['loop_ref']:
                for head,piece in heads:
                    pending=[piece]
                    period=lcm(*(p['step'] for _,p in tails),piece['step'])
                    if period>256:raise Pending('ws_issue_distance_domain_budget')
                    for distance in range(1,period+1):
                        for tail,source in tails:
                            shifted=dict(source,first=source['first']+distance)
                            rest=[]
                            for target in pending:
                                if hit:=intersection(shifted,target):
                                    graph.add(tail,head,coordinate(graph.views[tail],dict(hit,first=hit['first']-distance)),
                                        coordinate(graph.views[head],hit),'iteration_issue_order',
                                        phase='done' if graph.views[tail]['source_event_ref'] in waits else 'start')
                                rest.extend(subtract(target,shifted))
                            pending=rest
                        if not pending:break
            end=max(last(p) for _,p in tails)
            final=[(ref,dict(first=end,step=1,count=1)) for ref,p in tails
                   if intersection(p,dict(first=end,step=1,count=1))]
            # Compact consequences of program issue order. These are START
            # constraints, not an assumed completion of asynchronous work.
            for a,start in initial:
                for b,domain in heads:
                    for part in subtract(domain,start) if a==b else (domain,):
                        graph.add(a,b,dict(coordinate(graph.views[a],start),step=0,count=part['count']),
                            coordinate(graph.views[b],part),'section_entry_issue',phase='start')
            for b,stop in final:
                for a,domain in tails:
                    for part in subtract(domain,stop) if a==b else (domain,):
                        graph.add(a,b,coordinate(graph.views[a],part),
                            dict(coordinate(graph.views[b],stop),step=0,count=part['count']),
                            'section_exit_issue',phase='start')
            previous=tails


def values(facts,prepared,graph,events):
    owners=defaultdict(list)
    for ref in events:owners[graph.views[ref]['source_event_ref']].append(ref)
    for ref,event in events.items():
        view=graph.views[ref];op=facts.m.operations[event.operation_ref]
        for source in facts.value_sources(op,event.guards):
            if source not in owners:
                if source in graph.pending_sources:
                    graph.pending_value_relations.append(dict(source_operation_ref=source,target_domain_ref=ref,
                        needed='source_occurrence_domain'))
                    graph.require('ws_value_source_occurrence_unresolved',event.operation_ref,
                        source_operation_ref=source,consumer='value_dependency')
                    continue
                graph.external_values.append(dict(source_operation_ref=source,target_domain_ref=ref));continue
            matched=False
            for prior in owners[source]:
                pv=graph.views[prior]
                if facts.actor_overlap(events[prior],event) is False:continue
                if pv['section_ref']==view['section_ref'] and pv['order']<view['order']:
                    if hit:=intersection(pv['coordinates'],view['coordinates']):
                        graph.add(prior,ref,coordinate(pv,hit),coordinate(view,hit),'value_or_control');matched=True
                elif pv['order']<view['order']:
                    # A lexical value outside the target loop is reused by all
                    # target occurrences. Loop-exit memory values are handled
                    # by the memory frontier, not guessed through this rule.
                    a=singleton(pv,tail=True);b=coordinate(view,view['coordinates'])
                    a=dict(a,step=0,count=b['count'])
                    graph.add(prior,ref,a,b,'external_section_value');matched=True
            if not matched:graph.require('ws_value_source_order_unresolved',event.operation_ref,source_operation_ref=source)
