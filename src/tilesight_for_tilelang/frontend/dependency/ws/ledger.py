"""Generation closure over ordered actor strands, including finite boundaries.

Source order ranks sections only within the same physical actor. Across actors,
only matching generation credits and transactions establish a release.
"""
from collections import defaultdict
from ..facts import integer
from .series import intersection
from .normalize import Pending
from .strands import sections,ranked,summary


def analyze(facts, prepared, normalized):
    return _analyze(facts, prepared, normalized)


def _analyze(facts, prepared, normalized, *, _wait_overrides=None):
    def order(row):
        return row.get('execution_order', (row['source_ordinal'],))
    records={p['event_ref']:p for p in prepared.protocol_inputs}
    events=dict(prepared.events)
    for row in prepared.external_protocol_refs:
        p=row['protocol'];records[p['event_ref']]=p
        events[p['event_ref']]=facts.event(row['operation_ref'],{},'')
    groups,declarations=defaultdict(list),defaultdict(list)
    for row in normalized['streams']:groups[row['storage_ref'],row['slot']].append(row)
    for row in prepared.barrier_initializations:declarations[row['storage_ref']].append(row)
    channels,relations,initial_waits=[],[],[]
    bases={}
    requirements=list(normalized['requirements'])

    def pending(channel,code,owner,**evidence):
        failed_proofs.add(proof_scope)
        row=dict(code=code,owner=owner,storage_ref=channel['storage_ref'],slot=channel['slot'],
                 consumer='ws_barrier_generation',**evidence)
        if row not in requirements:requirements.append(row)
        if row not in channel['requirements']:channel['requirements'].append(row)

    for (storage,slot),rows in sorted(groups.items()):
        c=dict(storage_ref=storage,slot=slot,threshold=None,status='unresolved',
               arrival_strands=[],wait_strands=[],requirements=[])
        failed_proofs=set();proof_scope='generation_basis'
        c['pending_effects']=tuple(r for r in normalized['pending_effects']
            if r.get('storage_ref') in (storage,None) and r.get('slot') in (slot,None))
        c['failed_proofs']=failed_proofs
        channels.append(c)
        ds=declarations[storage]
        if len(ds)!=1 or not 0<=slot<len(ds[0]['threshold_by_slot']):
            pending(c,'ws_barrier_initialization_unresolved',prepared.source_node_ref);continue
        threshold=integer(ds[0]['threshold_by_slot'][slot]);c['threshold']=threshold
        if threshold is None or threshold<=0:
            pending(c,'ws_barrier_threshold_unresolved',prepared.source_node_ref);continue
        incomplete_waits=[r for r in c['pending_effects'] if r['action']=='wait']
        incomplete_basis=[r for r in c['pending_effects'] if r['action']!='wait']
        if incomplete_basis:
            pending(c,'ws_barrier_effect_inventory_incomplete',prepared.source_node_ref,
                    effect_refs=tuple(r['event_ref'] for r in incomplete_basis));continue
        arrivals,waits,transactions=defaultdict(list),defaultdict(list),[]
        expectations=[]
        weights,representative={},{}
        for row in rows:
            eid=row['event_ref'];e=events[eid];p=records[eid]
            actor=facts.actor_key(e);representative[actor]=e
            credit=None;action=row['action']
            if action in ('expect_tx','arrive_expect_tx'):
                expectations.append(row)
            if action in ('arrive','associate_cp_async','arrive_expect_tx'):
                # .noinc consumes the initialization credit once per issuer.
                # Its deferred completion is lowered separately from issue in
                # cp_async.py; a commit is neither an arrival nor a wait.
                count=(e.participants.value or {}).get('count')
                credit=integer(count.value) if count and count.state=='known' else None
                if credit is None or credit<=0:pending(c,'ws_arrival_count_unresolved',eid)
            elif action=='expect_tx':pass
            elif action=='wait':waits[actor].append(row)
            elif action=='submit':
                transactions.append(row)
                emit=p.get('annotations',{}).get('emit_arrive',{}).get('value')
                flag=integer(emit.value) if emit and emit.state=='known' else 0 if emit is None else None
                if p.get('missing_fields') or flag not in (0,1):pending(c,'ws_tma_completion_rule_unresolved',eid)
                elif flag==1:credit=1
            else:pending(c,'ws_barrier_effect_rule_unresolved',eid,action=action)
            if credit is not None:
                arrivals[actor].append(row)
                if weights.setdefault(actor,credit)!=credit:pending(c,'ws_arrival_strand_weight_varies',eid)
        actors=list(arrivals)
        for i,a in enumerate(actors):
            for b in actors[i+1:]:
                if facts.actor_overlap(representative[a],representative[b]) is not False:
                    pending(c,'ws_arrival_strands_overlap',representative[b].event_id)
        # An initialized, never-arrived slot can already satisfy a phase-one
        # entry wait. It does not need a fictitious threshold's worth of credit.
        # Restrict this to singleton waits and a complete effect inventory;
        # repeated generations or any transaction still need normal closure.
        if (not arrivals and not transactions and not expectations and not c['pending_effects'] and not failed_proofs
                and waits and all(r['phase']==1 and r['count']==1 for strand in waits.values() for r in strand)):
            for strand in waits.values():
                for wait in strand:
                    initial_waits.append(dict(event_ref=wait['event_ref'],storage_ref=storage,slot=slot,
                        loop_ref=wait['loop_ref'],coordinate=wait['first'] if wait['loop_ref'] else None,
                        generation=-1,reason='initial_phase_already_satisfied'))
            c['status']='closed'
            c['exit_state']=dict(next_generation=0,phase=0,condition='initialized_without_arrivals',wait_frontiers=())
            continue
        if sum(weights.values())!=threshold:
            pending(c,'ws_barrier_credit_mismatch',prepared.source_node_ref,
                    expected=threshold,observed=sum(weights.values()))
        arrival_sections={};arrival_ranked={}
        for actor,strand in arrivals.items():
            try:parts=sections(strand,prepared)
            except Pending as exc:
                pending(c,str(exc),strand[0]['event_ref']);continue
            arrival_sections[actor]=parts
            arrival_ranked[actor]=[(row,rank) for part in parts for row,rank in ranked(part)]
            c['arrival_strands'].append(dict(credit=weights[actor],sections=tuple(summary(p) for p in parts),
                event_refs=tuple(dict.fromkeys(r['event_ref'] for r in strand))))
        counts={sum(s['occurrence_count'] for s in parts) for parts in arrival_sections.values()}
        if len(counts)>1:pending(c,'ws_arrival_generation_count_mismatch',prepared.source_node_ref)
        if 'generation_basis' in failed_proofs:continue
        proof_scope='transaction_mapping'
        tx_ranked=[];expected_ranked=[]
        for tx in transactions+expectations:
            # An omitted wait may separate a submit from its associated arrival.
            # Do not guess that sequencing boundary, even for a different event.
            if any(r['event_ref'] not in events or facts.actor_overlap(events[r['event_ref']],events[tx['event_ref']]) is not False
                   for r in incomplete_waits):
                pending(c,'ws_transaction_wait_boundary_unresolved',tx['event_ref']);continue
            actor=facts.actor_key(events[tx['event_ref']]);parts=arrival_sections.get(actor,())
            matched=[]
            if tx['loop_ref']:
                # The submit either contributes its own elected credit, or
                # belongs to the next arrival on this actor/channel. Source
                # round alone is insufficient when a round has two arrivals.
                pairs=arrival_ranked.get(actor,())
                ordinals=sorted({order(r) for r,_ in pairs
                    if r['loop_ref']==tx['loop_ref'] and order(r)>=order(tx)})
                for ordinal in ordinals:
                    candidates=[(r,ar) for r,ar in pairs
                        if r['loop_ref']==tx['loop_ref'] and order(r)==ordinal]
                    hits=[(r,ar,hit) for r,ar in candidates if (hit:=intersection(tx,r))]
                    if not hits:continue
                    if sum(hit['count'] for _,_,hit in hits)!=tx['count']:break
                    if any(w['loop_ref']==tx['loop_ref'] and
                           order(tx)<order(w)<ordinal and intersection(tx,w)
                           for w in waits.get(actor,())):break
                    for row,rank,hit in hits:
                        mapped=dict(first=rank['first']+(hit['first']-row['first'])//row['step']*rank['step'],
                            step=hit['step']//row['step']*rank['step'],count=hit['count'])
                        matched.append((dict(tx,**hit),mapped))
                    break
                if not matched:
                    from .transactions import finite_batch
                    batch = finite_batch(facts, prepared, tx, parts, waits.get(actor, ()), events)
                    if batch is not None:matched.append(batch)
            else:
                # Never jump across a loop or wait to find an explicit credit.
                for part in parts:
                    if part['end']<tx['source_ordinal']:continue
                    if part['kind']!='once':break
                    if any(w['loop_ref'] is None and tx['source_ordinal']<w['source_ordinal']<part['start']
                           for w in waits.get(actor,())):break
                    matched=[(tx,dict(first=part['offset'],step=1,count=1))];break
            if not matched:pending(c,'ws_transaction_generation_unresolved',tx['event_ref'])
            else:
                (expected_ranked if tx['action'] in ('expect_tx','arrive_expect_tx') else tx_ranked).extend(matched)
        if 'transaction_mapping' in failed_proofs:continue
        raw_tma=any(facts.m.operations[events[r['event_ref']].operation_ref].semantics['opcode']=='tl.tma_load'
                    for r in transactions)
        if expectations or raw_tma:
            proof_scope='transaction_balance'
            from .transactions import balance
            try:balance(facts,events,records,expected_ranked,tx_ranked)
            except Pending as exc:
                pending(c,str(exc),prepared.source_node_ref)
                continue
            c['transaction_balance']=dict(status='closed',expected_event_refs=tuple(
                dict.fromkeys(r['event_ref'] for r,_ in expected_ranked)),
                completed_event_refs=tuple(dict.fromkeys(r['event_ref'] for r,_ in tx_ranked)),
                basis='bytes_per_generation')
        basis=dict(arrivals=arrival_ranked,waits={},failed_waits={},count=next(iter(counts)))
        bases[storage,slot]=basis
        candidates=[];local_initial=[];wait_tails=[]
        def add_relation(source,srank,target,trank,match,reason):
            # Outer sequential regions drain before proceeding. Do not turn a
            # later external arrival into a release of an earlier WS wait, or
            # let an external prefix wait depend on the not-yet-entered scope.
            backward=(source.get('external') and source.get('boundary_position')=='suffix'
                      and not target.get('external')) or (
                      target.get('external') and target.get('boundary_position')=='prefix'
                      and not (source.get('external') and source.get('boundary_position')=='prefix'))
            if backward:
                pending(c,'ws_external_sequence_dependency_conflict',target['event_ref'],source_event_ref=source['event_ref'])
            else:candidates.append(relation(source,srank,target,trank,match,storage,slot,reason))
        for actor,strand in waits.items():
            proof_scope='wait_mapping:'+str(len(c['wait_strands']))+':'+strand[0]['event_ref']
            # Failed normalization of a wait may shift all subsequent ranks on
            # that issuer strand. Keep only strands proved physically disjoint.
            if any(r['event_ref'] not in events or facts.actor_overlap(events[r['event_ref']],events[strand[0]['event_ref']]) is not False
                   for r in incomplete_waits):
                pending(c,'ws_wait_strand_inventory_incomplete',strand[0]['event_ref']);continue
            candidate_start,initial_start=len(candidates),len(local_initial)
            try:parts=sections(strand,prepared)
            except Pending as exc:
                pending(c,str(exc),strand[0]['event_ref']);continue
            first=min(parts[0]['rows'],key=lambda r:(r['first'],order(r)))
            prior_counts=[]
            for source_actor,aps in arrival_sections.items():
                prior=0
                for section in aps:
                    external_prefix=all(r.get('external') and r.get('boundary_position')=='prefix' for r in section['rows'])
                    same_actor_arrival=(source_actor==actor and section['end']<parts[0]['start']
                        and all(r['action']=='arrive' for r in section['rows'])
                        and not any(tr['first']<section['offset']+section['occurrence_count']
                                    and not tx.get('external') for tx,tr in tx_ranked))
                    if not external_prefix and not same_actor_arrival:break
                    prior+=section['occurrence_count']
                prior_counts.append(prior)
            entry_generation=min(prior_counts)
            shift=entry_generation-int(first['phase']!=entry_generation%2)
            # An in-scope asynchronous prefix may race the first parity test.
            # It cannot establish an already-completed generation by issue order.
            if shift<entry_generation and any(
                tx['loop_ref'] is None and not tx.get('external')
                and facts.actor_key(events[tx['event_ref']])==actor
                and tx['source_ordinal']<parts[0]['start'] and tr['first']>=entry_generation
                for tx,tr in tx_ranked):
                pending(c,'ws_wait_entry_completion_unresolved',first['event_ref']);continue
            # A real prefix wait anchors the generation sequence. Parity
            # alone cannot recover omitted initial traversals.
            if parts[0]['kind']=='loop' and any(
                parts[0]['basis']['first']>=p['basis']['first']+p['basis']['step']
                for aps in arrival_sections.values() for p in aps[:1] if p['kind']=='loop'):
                pending(c,'ws_wait_entry_epoch_unresolved',first['event_ref']);continue
            c['wait_strands'].append(dict(initial_generation=shift,entry_generation=entry_generation,
                sections=tuple(summary(p) for p in parts),
                event_refs=tuple(dict.fromkeys(r['event_ref'] for r in strand))))
            mapped=(_wait_overrides or {}).get((storage,slot,actor))
            if mapped is None:
                mapped=[pair for part in parts for pair in ranked(part,shift)]
            else:
                c['wait_strands'][-1]['generation_mapping']=dict(
                    basis='reciprocal_publication_bounds',
                    assignments=tuple(dict(event_ref=w['event_ref'],coordinates={k:w[k]
                        for k in ('first','step','count')},generations=r,
                        inner_bindings=w.get('inner_bindings',())) for w,r in mapped))
            for wait,wr in mapped:
                if wr['first']%2!=wait['phase'] or (wr['count']>1 and wr['step']%2):
                    pending(c,'ws_wait_phase_generation_mismatch',wait['event_ref']);continue
                if wr['first']<0:
                    local_initial.append(dict(event_ref=wait['event_ref'],storage_ref=storage,slot=slot,
                        loop_ref=wait['loop_ref'],coordinate=wait['first'] if wait['loop_ref'] else None,
                        generation=-1,reason='initial_phase_already_satisfied'))
                for pairs in arrival_ranked.values():
                    covered=0
                    for arrive,ar in pairs:
                        match=intersection(ar,wr)
                        if match:
                            covered+=match['count']
                            add_relation(arrive,ar,wait,wr,match,'barrier_arrival')
                    if covered!=wr['count']-int(wr['first']<0):pending(c,'ws_wait_generation_uncovered',wait['event_ref'])
                for tx,tr in tx_ranked:
                    if match:=intersection(tr,wr):
                        add_relation(tx,tr,wait,wr,match,'tma_transaction_complete')
                for expected,er in expected_ranked:
                    if match:=intersection(er,wr):
                        add_relation(expected,er,wait,wr,match,'barrier_transaction_expected')
            wait_tails.append(dict(event_refs=tuple(dict.fromkeys(r['event_ref'] for r in strand)),
                                   last_generation=max(r['first']+(r['count']-1)*r['step'] for _,r in mapped)))
            if proof_scope in failed_proofs:
                del candidates[candidate_start:];del local_initial[initial_start:]
                wait_tails.pop()
                basis['failed_waits'][actor]=strand
            else:
                basis['waits'][actor]=mapped
        relations.extend(candidates);initial_waits.extend(local_initial)
        if incomplete_waits:
            proof_scope='wait_inventory'
            pending(c,'ws_wait_effect_inventory_incomplete',prepared.source_node_ref,
                    effect_refs=tuple(r['event_ref'] for r in incomplete_waits))
        if failed_proofs:continue
        c['status']='closed'
        generation_count=next(iter(counts))
        c['exit_state']=dict(next_generation=generation_count,phase=generation_count%2,
            condition='after_all_arrivals_and_transactions_complete',wait_frontiers=tuple(wait_tails))
    for channel in channels:
        channel['failed_proofs']=tuple(sorted(channel['failed_proofs']))
    if _wait_overrides is None and bases:
        from .handoff import recover,ordered_bridges
        actor_events={facts.actor_key(e):e for e in events.values()}
        overrides,proofs=recover(bases,prepared,covers=lambda a,b:
            a==b or facts.actor_covers(actor_events[a],actor_events[b]) is True,
            bridges=ordered_bridges(facts,prepared,events))
        if overrides:
            result=_analyze(facts,prepared,normalized,_wait_overrides=overrides)
            result['generation_mapping_proofs']=proofs
            return result
    links=defaultdict(set)
    for rel in relations:
        if rel.get('generation_batch'):continue
        a,b=rel['source_loop_ref'],rel['target_loop_ref']
        if a and b and a!=b and facts.actor_overlap(events[rel['source']],events[rel['target']]) is False:
            links[a].add(b);links[b].add(a)
    loop_groups=[];seen=set()
    for start in sorted(links):
        if start in seen:continue
        component=set();stack=[start]
        while stack:
            node=stack.pop()
            if node in component:continue
            component.add(node);stack.extend(links[node]-component)
        seen.update(component)
        loop_groups.append(dict(loop_refs=tuple(sorted(component)),channel_keys=tuple(sorted({
            (r['storage_ref'],r['slot']) for r in relations
            if r['source_loop_ref'] in component and r['target_loop_ref'] in component}))))
    return dict(channels=tuple(channels),relations=tuple(relations),initial_waits=tuple(initial_waits),
        pending_effects=normalized['pending_effects'],
        coupled_loop_groups=tuple(loop_groups),requirements=requirements,
        status='completed_with_requirements' if requirements else 'mbarrier_complete',
        boundary_policy=dict(external_prefix='complete_before_ws_scope',
                             external_suffix='after_ws_scope_completion',
                             internal_prefix='actor_order_and_protocol_only'),
        rule='fixed_strand_generation',main_loop_expansion=False)


def relation(source,srank,target,trank,common,storage,slot,reason):
    def project(row,rank):
        return dict(kind='iteration' if row['loop_ref'] else 'once',
            first=row['first']+(common['first']-rank['first'])//rank['step']*row['step'],
            step=common['step']//rank['step']*row['step'],count=common['count'])
    a,b=project(source,srank),project(target,trank)
    batch=source.get('generation_batch')
    if batch:
        a=dict(kind='iteration',first=source['first'],step=source['step'],count=source['count'])
        b=dict(b,step=0,count=a['count'])
    periodic=source['loop_ref'] is not None and target['loop_ref'] is not None
    return dict(source=source['event_ref'],target=target['event_ref'],source_event='done',target_event='start',
        source_loop_ref=source['loop_ref'],target_loop_ref=target['loop_ref'],
        source_location='external' if source.get('external') else 'periodic' if source['loop_ref'] else 'boundary',
        target_location='external' if target.get('external') else 'periodic' if target['loop_ref'] else 'boundary',
        source_coordinates=a,target_coordinates=b,generations=common,storage_ref=storage,slot=slot,
        source_inner_bindings=source.get('inner_bindings',()),
        target_inner_bindings=target.get('inner_bindings',()),
        generation_batch=batch,
        distance=b['first']-a['first'] if periodic and not batch and (common['count']==1 or a['step']==b['step']) else None,reason=reason)
