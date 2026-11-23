"""Project proved task handoffs into a serialized average-task boundary.

This consumer never invents an arrival, changes a phase or adds workload. A
future-task prefetch may be folded onto its existing finite-prefix operation
only when both endpoints are outside the common pipeline. This is the existing
serial-boundary cost model, not an assertion of equal source task coordinates.
Variable tasks use an explicitly labeled repeated-average protocol proof;
their modeled generations are not reported as original source generations.
"""
from ..facts import integer
from .series import intersection


def _key(row):
    return row['storage_ref'], row['slot']


def endpoint(prepared, spec, row, side, streams, *, rebase_resource=False):
    """Locate an existing modeled occurrence; keep source task identity aside."""
    eid = row[side]
    if eid not in prepared.events:
        return None
    loop = row[side+'_loop_ref']
    tasks = set(spec['task_loop_refs'])
    if loop is not None and loop not in tasks:
        return None
    bindings = dict(row.get(side+'_inner_bindings', ()))
    # A second temporal task coordinate needs a multidimensional task map.
    if tasks.intersection(bindings):
        return None
    chain = prepared.event_placements[eid]['loop_refs']
    carrier = chain[0] if chain else None
    if carrier is not None and carrier not in bindings:
        return None
    point = bindings.pop(carrier) if carrier is not None else 0
    retained = tuple(bindings.items())
    candidates = [r for r in streams if r['event_ref']==eid
                  and r['storage_ref']==row['storage_ref'] and (rebase_resource or _key(r)==_key(row))
                  and r['loop_ref']==carrier and dict(r.get('inner_bindings', ()))==bindings
                  and r['first'] <= point <= r['first']+(r['count']-1)*r['step']
                  and (point-r['first']) % r['step']==0]
    if not candidates:
        return None
    keys={_key(r) for r in candidates}
    if len(keys)!=1:
        return None
    return dict(event_ref=eid,loop_ref=carrier,inner_bindings=retained,
                resource_frame=next(iter(keys)),
                coordinates=dict(kind='iteration' if carrier else 'once',first=point,step=1,count=1))


def part(facts, prepared, value):
    """Classify only proved finite prefix/suffix coordinates, not a guessed cut."""
    refs=prepared.loop_selection.get('candidate_loop_refs', ())
    bounds={}
    for ref in refs:
        axis=prepared.loops[ref]['axis']
        lo=integer(axis['lower'].value) if axis else None
        count=integer(axis['extent'].value) if axis else None
        if lo is None or count is None or count<=0:
            return None
        bounds[ref]=(lo,lo+count)
    if not bounds:
        return None
    lower=max(a for a,b in bounds.values()); upper=min(b for a,b in bounds.values())
    if lower>=upper:
        return None
    if value['loop_ref'] in bounds:
        point=value['coordinates']['first']
        return 'prefix' if point<lower else 'suffix' if point>=upper else 'core'
    if value['loop_ref'] is not None:
        return None
    event=prepared.events[value['event_ref']]
    positions=[prepared.event_placements[e]['source_ordinal'] for ref in refs
        for e in prepared.loops[ref]['event_refs']
        if facts.actor_overlap(event,prepared.events[e]) is True]
    if not positions:
        return None
    order=prepared.event_placements[value['event_ref']]['source_ordinal']
    return 'prefix' if order<min(positions) else 'suffix' if order>max(positions) else None


def project_channel(facts, prepared, spec, inputs, source, channel, *, repeated_model=False):
    """Return an all-or-nothing projection of one closed source channel."""
    key=_key(channel)
    projected={}; provenance=[]; carried=[]
    for index,row in enumerate(source['relations']):
        if _key(row)!=key:
            continue
        if row.get('generation_batch'):
            return None
        left,right=row['source_coordinates'],row['target_coordinates']
        def task_rank(side, coordinates):
            ref=row[side+'_loop_ref']
            if ref is None:
                return None
            lower=integer(spec['axes'][ref]['lower'].value)
            return coordinates['first']-lower
        source_rank,target_rank=task_rank('source',left),task_rank('target',right)
        if repeated_model and target_rank not in (None,0):
            # The repeated model proves the continuation; the executable
            # template remains its first task, not the union of slot frames.
            continue
        delta=None
        if row['source_loop_ref'] is not None and row['target_loop_ref'] is not None:
            if left['count']>1 and left['step']!=right['step']:
                return None
            delta=target_rank-source_rank
        a=endpoint(prepared,spec,row,'source',inputs['streams'],
                   rebase_resource=repeated_model and delta==-1)
        b=endpoint(prepared,spec,row,'target',inputs['streams'])
        if a is None or b is None:
            return None
        if delta not in (None,0):
            # Forward task edges are discharged by completion of the common
            # serial-loop body. Future->current edges need finite rebasing.
            if delta>0:
                carried.append(dict(source_relation_ref=index,task_distance=delta,
                    source=a,target=b,resolution='serial_task_exit_before_next_entry'))
                continue
            if delta!=-1 or part(facts,prepared,a)!='prefix' or part(facts,prepared,b)!='suffix':
                return None
        elif delta is None:
            # A source-scope prefix may only anchor the first task. Do not
            # collapse a broadcast from a later source task onto that prefix.
            if source_rank not in (None,0):
                return None
            if target_rank not in (None,0):
                return None
        value=dict(row,source_loop_ref=a['loop_ref'],target_loop_ref=b['loop_ref'],
            source_coordinates=a['coordinates'],target_coordinates=b['coordinates'],
            source_inner_bindings=a['inner_bindings'],target_inner_bindings=b['inner_bindings'],
            source_location='periodic' if a['loop_ref'] else 'boundary',
            target_location='periodic' if b['loop_ref'] else 'boundary',
            generations=dict(first=row['generations']['first'],step=1,count=1),
            generation_batch=None,distance=(b['coordinates']['first']-a['coordinates']['first']
                if a['loop_ref'] and b['loop_ref'] else None),
            assumptions=('persistent_finite_task_boundary_serialized',) if delta==-1 else ())
        token=(value['source'],value['target'],value['reason'],a['loop_ref'],b['loop_ref'],
               a['coordinates']['first'],b['coordinates']['first'],a['inner_bindings'],b['inner_bindings'])
        if token not in projected:
            projected[token]=value
        provenance.append(dict(source_relation_ref=index,task_distance=delta,
            source_task_coordinates=left,target_task_coordinates=right,
            source_generations=row['generations'],source=a,target=b,
            resource_frame_rebased=a['resource_frame']!=_key(row),
            resolution='finite_boundary_rebase' if delta==-1 else 'same_task_template'))
    # Every modeled wait must have a completion or proved serial entry. This
    # check uses its occurrence domain, not just presence of an operation ID.
    targets=[r['target'] for r in carried]+[dict(event_ref=r['target'],loop_ref=r['target_loop_ref'],
        inner_bindings=r['target_inner_bindings'],coordinates=r['target_coordinates']) for r in projected.values()]
    for wait in inputs['streams']:
        if _key(wait)!=key or wait['action']!='wait':
            continue
        points={p['coordinates']['first'] for p in targets if p['event_ref']==wait['event_ref']
            and p['loop_ref']==wait['loop_ref'] and dict(p['inner_bindings'])==dict(wait.get('inner_bindings',()))}
        # There are only finite inner protocol positions here, never task
        # occurrences. Compare cardinality/intersection without expanding them.
        covered=sum(intersection(wait,dict(first=p,step=1,count=1)) is not None for p in points)
        if covered!=wait['count']:
            return None
    return dict(relations=tuple(projected.values()),projection=tuple(provenance),carried=tuple(carried))


def repair(facts, prepared, inputs, result, source_task):
    """Consume source protocol evidence only for missing finite task handoffs."""
    allowed={'ws_wait_generation_uncovered','ws_wait_phase_generation_mismatch'}
    spec=prepared.task_analysis.get('averaging') or {}
    if source_task is None or spec.get('status')!='ready':
        return result
    candidates=[c for c in result['channels'] if c['requirements']
                and all(q['code'] in allowed for q in c['requirements'])]
    if not candidates:
        return result
    original_facts,original=source_task
    repeated_model=any(integer(m[field].value) is None for m in spec['means']
                       for field in ('source_lower','source_extent'))
    if repeated_model:
        from .averaging import project
        original_facts,original,proof_spec=project(original_facts,original,repeat_tasks=True)
        if proof_spec is None or proof_spec.get('status')!='ready':
            return result
    from .normalize import normalize
    from .named import analyze as named
    from .ledger import analyze
    original.named_analysis=named(original_facts,original)
    source_inputs=normalize(original_facts,original,budget=4096 if repeated_model else 256)
    source=analyze(original_facts,original,source_inputs)
    evidence=dict(schema='frontend-task-protocol-projection/v1',
        source_analysis=source,source_streams=source_inputs['streams'],channels=[],
        policy=('modeled_generation_proof_then_serial_finite_boundary_projection' if repeated_model
                else 'source_generation_proof_then_serial_finite_boundary_projection'),
        proof_domain='repeated_average_task' if repeated_model else 'source_task_domain',
        main_loop_expansion=False,work_ownership='unchanged_source_operation')
    prepared.task_analysis['protocol_boundary_projection']=evidence
    closed={_key(c):c for c in source['channels'] if c['status']=='closed'}
    result=dict(result); relations=list(result['relations']); issues=list(result['requirements'])
    channels=list(result['channels'])
    for channel in candidates:
        key=_key(channel)
        if key not in closed:
            continue
        mapping=project_channel(facts,prepared,spec,inputs,source,channel,repeated_model=repeated_model)
        if mapping is None:
            continue
        relations=[r for r in relations if _key(r)!=key]+list(mapping['relations'])
        issues=[q for q in issues if q not in channel['requirements']]
        # Do not present the failed single-task ordinal ledger as a repaired
        # hardware generation history. Closure belongs to the proof domain;
        # the modeled graph consumes its explicit coordinate projection.
        replacement=dict(storage_ref=key[0],slot=key[1],threshold=closed[key]['threshold'],
            status='closed',requirements=[],failed_proofs=(),pending_effects=(),
            proof_domain=evidence['proof_domain'],
            closure_basis=('modeled_task_protocol_and_serial_boundary_projection' if repeated_model
                           else 'source_task_protocol_and_serial_boundary_projection'))
        replacement['modeled_exit_state' if repeated_model else 'source_exit_state']=closed[key]['exit_state']
        channels[channels.index(channel)]=replacement
        evidence['channels'].append(dict(storage_ref=key[0],slot=key[1],
            unprojected_model_channel=channel,**mapping))
    result.update(channels=tuple(channels),relations=tuple(relations),requirements=issues,
        status='completed_with_requirements' if issues else 'mbarrier_complete')
    return result
