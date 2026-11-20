"""Actor-owned compact commit ranks and wait frontiers for WS.

A wait retires all locally known groups older than its retained depth. Completion
order is not assumed FIFO: every newly retired submission supplies its own done
constraint. Prefix, loop and suffix share ranks without main-loop expansion.
"""
from collections import defaultdict
from math import lcm
from ..facts import integer
from ..synchronization import complete_warps
from .normalize import Pending
from .domains import occurrences, check_order
from .series import intersection, last, lattice


def action(facts, prepared, record):
    event=prepared.events[record['event_ref']]
    rows=occurrences(facts,prepared,event)
    if not rows:return None
    op=facts.m.operations[event.operation_ref]
    mechanism=record['mechanism'];kind=record['action']
    implicit_commit=bool(record.get('implicit_commit'))
    implicit_wait=bool(record.get('implicit_wait'))
    depth=None
    if mechanism=='wgmma_group':
        if not complete_warps(facts,event,group_size=128):
            raise Pending('ws_wgmma_group_participants_unresolved')
        if kind=='submit' and implicit_commit:
            value=next((p.resolved_value for p in op.operands if p.operand_id.endswith('/arg:15')),None)
            depth=integer(value.value) if value and value.state=='known' else None
            if depth is None or not -1<=depth<=7:raise Pending('ws_wgmma_implicit_wait_unresolved')
            implicit_wait=depth>=0
    if kind=='wait':
        parameters=record.get('parameters',{})
        values=list(parameters.values())
        if mechanism=='tma_store_group':
            value=parameters.get('arg:'+str(record['count_argument']),{}).get('value')
            if record.get('completion_scope') not in ('source_read','full_transfer'):
                raise Pending('ws_queue_completion_scope_unresolved')
        else:
            value=values[0]['value'] if len(values)==1 else None
        depth=integer(value.value) if value and value.state=='known' else None
        if depth is None or depth<0 or depth>7:raise Pending('ws_queue_wait_limit_unresolved')
    if kind=='commit' and op.operands:raise Pending('ws_queue_commit_arguments_unresolved')
    if implicit_wait and depth is None:depth=0
    place=prepared.event_placements[event.event_id]
    return dict(event_ref=event.event_id,kind=kind,mechanism=mechanism,
        loop_ref=place['loop_refs'][0] if place['loop_refs'] else None,
        source_ordinal=place['source_ordinal'],occurrences=rows,
        implicit_commit=implicit_commit,implicit_wait=implicit_wait,retained=depth,
        completion_scope=record.get('completion_scope','full_transfer'))


def sections(prepared, actions, facts=None):
    # Source statement order alone cannot order submit(k+1) against wait(k).
    # Make finite inner occurrences distinct actions, keeping the outer axis
    # compact and retaining source identity plus exact inner coordinates.
    repeated = {a['loop_ref'] for a in actions if any(
        intersection(x, y) for i, x in enumerate(a['occurrences']) for y in a['occurrences'][i+1:])}
    expanded = []
    for action in actions:
        if action['loop_ref'] not in repeated:
            # A lowered slot-selector loop has mutually exclusive inner
            # coordinates: it still executes this instruction once per main
            # round. Retain the union; endpoint domains select the slot later.
            expanded.append(dict(action, action_key=(action['event_ref'], None),
                                 execution_order=(action['source_ordinal'],)))
            continue
        buckets = defaultdict(list)
        for row in action['occurrences']:
            buckets[tuple(row.get('inner_bindings', ()))].append(row)
        for bindings, rows in buckets.items():
            if bindings and facts is None:
                raise Pending('ws_queue_inner_order_unresolved')
            if facts is not None:
                from .memory import order_key
                order = order_key(facts, prepared, prepared.events[action['event_ref']], dict(bindings))
            else:
                order = (action['source_ordinal'],)
            expanded.append(dict(action, occurrences=rows, inner_bindings=bindings,
                                 action_key=(action['event_ref'], bindings), execution_order=order))
    groups=defaultdict(list)
    for a in expanded:groups[('loop',a['loop_ref']) if a['loop_ref'] else ('once',a['event_ref'])].append(a)
    result=[]
    for (kind,ref),items in groups.items():
        items.sort(key=lambda a:a['execution_order'])
        if ref not in repeated:
            for i, left in enumerate(items):
                for right in items[i+1:]:
                    check_order(left, right)
        if kind=='loop':
            axis=prepared.loops[ref]['axis']
            lo,n=integer(axis['lower'].value),integer(axis['extent'].value)
            positions=[prepared.event_placements[e]['source_ordinal'] for e in prepared.loops[ref]['event_refs']]
            start,end=min(positions),max(positions)
        else:lo,n,start,end=0,1,items[0]['source_ordinal'],items[0]['source_ordinal']
        if kind!='loop':
            result.append(dict(loop_ref=None,lower=lo,count=n,start=start,end=end,actions=items));continue
        # Partition only the protocol analysis domain. Preserve source loop IDs,
        # operation IDs and absolute coordinates across every interval.
        cuts={lo,lo+n};domains={}
        for a in items:
            rows=a['occurrences'];whole=lattice(rows)
            spans=[whole] if whole and whole['step']==1 else rows
            if any(intersection(x,y) for i,x in enumerate(spans) for y in spans[i+1:]):
                raise Pending('ws_queue_multiple_actions_per_round')
            domains[a['action_key']]=spans
            for r in spans:cuts.update((r['first'],last(r)+1))
        cuts=sorted(cuts)
        for left,right in zip(cuts,cuts[1:]):
            stride=lcm(*(r['step'] for a in items for r in domains[a['action_key']]
                         if r['first']<right and last(r)>=left))
            if stride>256:raise Pending('ws_queue_period_proof_budget')
            full=(right-left)//stride
            blocks=([(left,full,stride)] if full else [])
            tail=left+full*stride
            if tail<right:blocks.append((tail,1,right-tail))
            for base,count,width in blocks:
                active=[]
                for offset in range(width):
                    point=base+offset
                    for a in items:
                        if any(r['first']<=point<=last(r) and (point-r['first'])%r['step']==0
                               for r in domains[a['action_key']]):
                            active.append(dict(a,coordinate_offset=offset))
                result.append(dict(loop_ref=ref,lower=base,count=count,coordinate_step=width,
                    source_count=count*width,start=start,end=end,actions=active))
    result.sort(key=lambda s:s['start'])
    if any(a['end']>=b['start'] and not (a['loop_ref'] is not None and a['loop_ref']==b['loop_ref']
            and a['lower']+a.get('source_count',a['count'])==b['lower']) for a,b in zip(result,result[1:])):
        raise Pending('ws_queue_section_order_unresolved')
    return result


def coordinate(section,first,step,count,action=None):
    scale=section.get('coordinate_step',1)
    offset=(action or {}).get('coordinate_offset',0)
    return dict(kind='iteration' if section['loop_ref'] else 'once',
                first=section['lower']+first*scale+offset if section['loop_ref'] else 0,
                step=step*scale if section['loop_ref'] else 0,count=count)


def endpoint_bindings(action, side):
    return {side+'_inner_bindings': action['inner_bindings']} if 'inner_bindings' in action else {}


def submission_pair(action, owner, target, target_action, first, step, count, target_first, target_step):
    """Map submissions to a commit/wait; a finite batch belongs to one group."""
    batch = action.get('uncommitted_coordinates')
    if batch is not None:
        # Such submissions are attached only to the first commit occurrence.
        # All source coordinates finish before that single commit/wait.
        assert count == 1
        return batch, coordinate(target, target_first, 0, batch['count'], target_action)
    return (coordinate(owner, first, step, count, action),
            coordinate(target, target_first, target_step, count, target_action))


def solve_strand(parts):
    """Integer rank algebra; complexity depends on templates, not loop count."""
    groups,waits,commits=[],[],[]
    opened=[];base=0
    for section in parts:
        if section['count'] <= 0:
            section['groups_per_round']=0;section['base']=base
            continue
        has_commit=any(a['kind']=='commit' or a['implicit_commit'] for a in section['actions'])
        local=[];q=0
        for a in section['actions']:
            if a['kind']=='submit':
                if not has_commit:
                    a=dict(a,uncommitted_coordinates=coordinate(section,0,1,section['count'],a))
                opened.append((a,section))
            if a['kind']=='commit' or a['implicit_commit']:
                local.append(dict(commit=a,submissions=tuple(opened),section=section,ordinal=q))
                opened=[];q+=1
            if a['kind']=='wait' or a['implicit_wait']:
                waits.append(dict(action=a,section=section,before=q,base=base))
        if section['loop_ref'] and opened and q and section['count']>1:
            # A committed periodic body with a trailing open group needs its
            # own carried-group recurrence, unlike a finite submit-only loop.
            raise Pending('ws_queue_uncommitted_loop_body')
        grouped=[]
        for g in local:
            # Prefix/open-loop submissions belong to the first commit only;
            # later rounds must not submit that finite batch again.
            prefix=any(owner is not section for _,owner in g['submissions'])
            if prefix and section['count']>1:
                grouped.append(dict(g,iteration_offset=0,repeat_count=1))
                grouped.append(dict(g,submissions=tuple((a,s) for a,s in g['submissions'] if s is section),
                                    iteration_offset=1,repeat_count=section['count']-1))
            else:
                grouped.append(dict(g,iteration_offset=0,repeat_count=section['count']))
        for g in grouped:
            offset=g['iteration_offset'];n=g['repeat_count']
            g['ranks']=dict(first=base+g['ordinal']+offset*q,step=q,count=n)
            groups.append(g)
            for submit,owner in g['submissions']:
                if submit['event_ref']!=g['commit']['event_ref']:
                    source_coordinate,target_coordinate=submission_pair(submit,owner,section,g['commit'],
                        offset,1,n,offset,1)
                    commits.append(dict(source=submit['event_ref'],target=g['commit']['event_ref'],
                        source_event='start',target_event='start',reason='async_commit',
                        source_loop_ref=owner['loop_ref'],target_loop_ref=section['loop_ref'],
                        source_coordinates=source_coordinate, target_coordinates=target_coordinate,
                        distance=target_coordinate['first']-source_coordinate['first']
                            if owner['loop_ref'] is not None and owner['loop_ref']==section['loop_ref'] else None,
                        **endpoint_bindings(submit,'source'),
                        **endpoint_bindings(g['commit'],'target')))
        section['groups_per_round']=q;section['base']=base
        base+=q*section['count']
    relations=list(commits);frontiers=[];retired=-1;entry=[]

    def emit(group,matched,wait,target_first,target_step):
        rank=group['ranks'];owner=group['section'];section=wait['section']
        source_first=(matched['first']-rank['first'])//rank['step']+group['iteration_offset']
        source_step=matched['step']//rank['step'] if matched['count']>1 else 1
        target=wait['action']['event_ref']
        endpoints=[(a,s,'done','async_wait_complete') for a,s in group['submissions']]
        endpoints.append((group['commit'],owner,'start','async_wait_commit'))
        for a,s,event,reason in endpoints:
            # An implicit wait is the tile operation's own completion contract.
            if (a['event_ref']==target and a.get('inner_bindings',())==wait['action'].get('inner_bindings',())
                    and a.get('coordinate_offset',0)==wait['action'].get('coordinate_offset',0)
                    and s is section and source_first==target_first
                    and (matched['count']==1 or source_step==target_step)):
                continue
            sc,tc=submission_pair(a,s,section,wait['action'],source_first,source_step,
                                 matched['count'],target_first,target_step)
            relations.append(dict(source=a['event_ref'],target=target,source_event=event,target_event='start',
                source_loop_ref=s['loop_ref'],target_loop_ref=section['loop_ref'],
                source_coordinates=sc,target_coordinates=tc,groups=matched,reason=reason,
                **endpoint_bindings(a,'source'),
                **endpoint_bindings(wait['action'],'target'),
                distance=tc['first']-sc['first'] if s['loop_ref'] is not None and s['loop_ref']==section['loop_ref']
                    and (matched['count']==1 or sc['step']==tc['step']) else None))

    def interval(wait,index,low,high):
        if high<low:return
        desired=dict(first=low,step=1,count=high-low+1)
        for g in groups:
            if match:=intersection(g['ranks'],desired):emit(g,match,wait,index,0)

    for section in parts:
        records=[w for w in waits if w['section'] is section]
        q=section['groups_per_round'];n=section['count'];prior=retired
        fs=[w['base']+w['before']-w['action']['retained']-1 for w in records]
        if not fs:continue
        for j,w in enumerate(records):
            f=fs[j]
            if w['base']+w['before']==0:entry.append(w['action']['event_ref'])
            before=max([prior]+fs[:j])
            interval(w,0,before+1,f)
            frontiers.append(dict(event_ref=w['action']['event_ref'],loop_ref=section['loop_ref'],
                first=f,step=q,count=n,retained_groups=w['action']['retained']))
            if n<=1 or q==0:continue
            # All previous waits: earlier actions in this round, all actions
            # in the preceding round, and the last preceding section frontier.
            h=max(fs[:j]+[max(fs)-q])
            if f<=h:continue
            first=max(1,(prior-f)//q+1)
            if first>=n:continue
            if h+q*first<prior:
                interval(w,first,prior+1,f+q*first);first+=1
            for offset in range(1,f-h+1):
                if first>=n:break
                desired=dict(first=h+offset+q*first,step=q,count=n-first)
                for g in groups:
                    if match:=intersection(g['ranks'],desired):
                        index=first+(match['first']-desired['first'])//q
                        emit(g,match,w,index,match['step']//q)
        retired=max(retired,max(fs)+q*(n-1))
    pending=[]
    for g in groups:
        ranks=g['ranks'];lo=max(retired+1,0)
        if lo<=last(ranks):
            if match:=intersection(ranks,dict(first=lo,step=1,count=last(ranks)-lo+1)):
                pending.append(dict(commit_ref=g['commit']['event_ref'],
                    submission_refs=tuple(a['event_ref'] for a,_ in g['submissions']),
                    loop_ref=g['section']['loop_ref'],groups=match))
    return dict(relations=tuple(relations),wait_frontiers=tuple(frontiers),
        entry_waits=tuple(entry),exit_state=dict(committed_group_count=base,retired_through=retired,
            pending_groups=tuple(pending),uncommitted=tuple(a['event_ref'] for a,_ in opened),
            uncommitted_domains=tuple(dict(event_ref=a['event_ref'],loop_ref=s['loop_ref'],
                coordinates=a.get('uncommitted_coordinates',coordinate(s,0,1,s['count'],a))) for a,s in opened)),
        groups=tuple(dict(commit_ref=g['commit']['event_ref'],
            submission_refs=tuple(a['event_ref'] for a,_ in g['submissions']),
            loop_ref=g['section']['loop_ref'],ranks=g['ranks']) for g in groups))


def solve_bulk_strand(parts):
    """One issuer's bulk group ranks, with independent read/write frontiers.

    A full-transfer wait also witnesses source reads. A read wait must never
    retire the write frontier or become an async_wait_complete publication.
    Reuse the compact ordinal algebra; neither pass enumerates task rounds.
    """
    def copy_parts(full):
        return [dict(s,actions=[a for a in s['actions'] if not (
            full and a['kind']=='wait' and a['completion_scope']=='source_read')]) for s in parts]
    full=solve_strand(copy_parts(True))
    reads=solve_strand(copy_parts(False))
    read_waits={a['event_ref'] for s in parts for a in s['actions']
                if a['kind']=='wait' and a['completion_scope']=='source_read'}
    full['relations']+=tuple(r for r in reads['relations']
                            if r['reason']=='async_wait_commit' and r['target'] in read_waits)
    full['read_completions']=tuple(dict(r,reason='async_source_read_complete',
        source_event='source_read_done',completion_scope='source_read')
        for r in reads['relations'] if r['reason']=='async_wait_complete')
    full['read_wait_frontiers']=reads['wait_frontiers']
    full['read_exit_state']=reads['exit_state']
    return full


def attach_bulk_waits(facts, representatives, waits):
    """A wait joins only queues owned by participating issuers, not a CTA pool."""
    attached=defaultdict(list);requirements=[];empty=[]
    for event,action in waits:
        found=False
        for key,issuer in representatives.items():
            if key[0]!='tma_store_group':continue
            if facts.actor_covers(event,issuer):
                attached[key].append(action);found=True
            elif facts.actor_overlap(event,issuer) is not False:
                requirements.append(dict(code='ws_queue_wait_actor_scope_unresolved',
                    owner=event.event_id,issuer=issuer.event_id,mechanism='tma_store_group',
                    consumer='ws_async_queue'))
                found=True
        if not found:empty.append(event.event_id)
    return attached,requirements,tuple(empty)


def analyze(facts, prepared):
    cells=defaultdict(list);representatives={};requirements=[];invalid=set()
    bulk_waits=[]
    def pending(code,owner,mechanism):
        requirements.append(dict(code=code,owner=owner,mechanism=mechanism,consumer='ws_async_queue'))
    for p in prepared.protocol_inputs:
        if p['mechanism'] in ('async_copy_unknown','tma_unknown'):
            pending('ws_queue_mechanism_unresolved',p['event_ref'],p['mechanism'])
        if p['mechanism'] not in ('wgmma_group','cp_async_group','tma_store_group'):continue
        event=prepared.events[p['event_ref']];key=(p['mechanism'],facts.actor_key(event))
        try:
            if a:=action(facts,prepared,p):
                if p['mechanism']=='tma_store_group' and p['action']=='wait':
                    bulk_waits.append((event,a));continue
                cells[key].append(a);representatives[key]=event
        except Pending as exc:
            representatives[key]=event
            invalid.add(key);pending(str(exc),event.event_id,key[0])
    attached,issues,empty=attach_bulk_waits(facts,representatives,bulk_waits)
    requirements.extend(issues)
    for key,actions in attached.items():cells[key].extend(actions)
    keys=list(representatives)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            if a[0]==b[0] and facts.actor_overlap(representatives[a],representatives[b]) is not False:
                invalid.update((a,b));pending('ws_queue_actor_domain_mismatch',representatives[b].event_id,b[0])
    strands=[]
    for key,actions in cells.items():
        if key in invalid:continue
        try:
            parts=sections(prepared,actions,facts)
            result=solve_bulk_strand(parts) if key[0]=='tma_store_group' else solve_strand(parts)
            # Read witnesses stay separate from full completion/publication.
            # The common scheduling endpoint projection binds their timing.
            result.update(mechanism=key[0],participant_ref=representatives[key].operation_ref,
                          event_refs=tuple(a['event_ref'] for a in actions))
            strands.append(result)
        except Pending as exc:pending(str(exc),actions[0]['event_ref'],key[0])
    return dict(strands=tuple(strands),requirements=requirements,main_loop_expansion=False,
        supported_mechanisms=('wgmma_group','cp_async_group','tma_store_group'),
        empty_bulk_waits=empty,
        status='completed_with_requirements' if requirements else 'local_queues_complete',
        entry_policy='only_locally_observed_groups',exit_policy='retain_pending_groups')
