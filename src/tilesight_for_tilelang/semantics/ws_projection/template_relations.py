"""Rebind solved P2 relations to logical WS operation templates."""
from collections import defaultdict
from dataclasses import replace

from ..model_facts import Operation, Dependency
from ..scheduling_plan.ws_dependency.series import Series
from .relations import intersection
from .conversion_contracts import EventDisposition, RelationDisposition, TemplateRelationProjection
from .operation_templates import maps
from .work import union_terms, measure, intersection_measure


def exact_interval(domains, first, count):
    if any(series.count and (series.first < first or series.last >= first+count) for series in domains):
        return False
    return measure(union_terms(domains)) == count


def stable_unique(values):
    """Deterministic reporting order for heterogeneous optional fields."""
    return tuple(sorted(set(values),key=repr))


def periodic_coverage(domains, first, count):
    """Classify finite evidence for a recurring dependency.

    Fragments outside the mathematically valid source window are boundary
    evidence. A dense interior observed in at least two rounds may be
    conservatively extrapolated to the steady-state edge; a boundary-only or
    non-contiguous fragment must not be mistaken for periodic evidence.
    """
    if count<=0:
        return 'boundary_only',(first,count,0,measure(union_terms(domains)),None,None)
    expected=Series(first,1,count)
    terms=union_terms(domains)
    inside=tuple(common for domain in domains
                 if (common := intersection(domain,expected)) is not None)
    covered=intersection_measure(terms,((expected,1),))
    total=measure(terms)
    detail=(first,count,covered,total-covered,
            None if not inside else min(value.first for value in inside),
            None if not inside else max(value.last for value in inside))
    if covered==count:
        return ('exact' if total==covered else 'exact_with_boundary'),detail
    if not covered:
        return 'boundary_only',detail
    low,high=detail[-2:]
    if covered>=2 and covered==high-low+1:
        return 'extrapolated',detail
    return 'incomplete',detail


def flip_peer_domain(relation, flip_id):
    """A flip has no P2 loop axis; its peer occurrence establishes its round."""
    return relation.target_domain if relation.source == flip_id else relation.source_domain


def flip_phase(relation, flip_id):
    """Return the explicit sub-generation phase for this flip occurrence."""
    domain = relation.source_domain if relation.source == flip_id else relation.target_domain
    return None if domain is None else domain.phase


def consume_flip_axis_issues(relation, flip_ids):
    if relation.source not in flip_ids and relation.target not in flip_ids:
        return relation.issues
    return tuple(issue for issue in relation.issues if not (
        isinstance(issue, tuple) and len(issue) >= 2 and
        issue[0] == 'coordinate_axis_not_mapped' and str(issue[1]).startswith('barrier:')))


def conservative_event_envelopes(grouped):
    """Merge round-varying event kinds into one conservative backend edge."""
    buckets=defaultdict(list)
    for dependency,domains in grouped.items():
        buckets[(dependency.source,dependency.target,dependency.distance)].append((dependency,domains))
    merged,requirements,audit={},[],[]
    for (source,target,distance),rows in buckets.items():
        source_events={dependency.source_event for dependency,_ in rows}
        target_events={dependency.target_event for dependency,_ in rows}
        if not source_events <= {'start','done'} or not target_events <= {'start','done'}:
            requirements.append((source,target,'relation_event_envelope_unsupported',
                                 tuple(sorted(source_events)),tuple(sorted(target_events))))
            continue
        # A later source event and an earlier target event are the conservative
        # envelope: every original relation remains satisfied in every round.
        source_event='done' if 'done' in source_events else 'start'
        target_event='start' if 'start' in target_events else 'done'
        dependency=Dependency(source,source_event,target,target_event,distance)
        merged[dependency]=[domain for _,domains in rows for domain in domains]
        audit.append(('event_envelope',tuple(dependency for dependency,_ in rows),dependency))
    return merged,requirements,audit


def project_template_relations(scope_id, plan, relations, flips, templates, work,
                               placements, minimum, count, external):
    operations,event_map,regions = maps(templates)
    operations = {op.instance_id:op for op in work.operations}
    dispositions = list(templates.dispositions)
    requirements,relation_rows,audit = [],[],[]

    def add(members,region,operation,disposition='barrier_flip'):
        identity=scope_id+':periodic:'+str(len(operations))
        operations[identity]=replace(operation,instance_id=identity)
        regions[identity]=region
        for member in members:
            event_map[member]=identity
            dispositions.append(EventDisposition(member,identity,region,disposition))
        return identity

    flip_candidates=[]
    flip_event_map={}
    flip_ids={flip.event_id for flip in flips}
    for flip in flips:
        touching=[relation for relation in relations
                  if relation.kind!='empty' and flip.event_id in (relation.source,relation.target)
                  and not relation.source==relation.target==flip.event_id]
        if not touching:
            continue
        known_phases={flip_phase(relation,flip.event_id) for relation in touching
                      if flip_phase(relation,flip.event_id) is not None}
        phase_buckets=defaultdict(lambda:dict(neighbors=[],domains=[],missing=set(),
                                              external_seed=False))
        for relation in touching:
            outgoing=relation.source==flip.event_id
            peer=relation.target if outgoing else relation.source
            # Flip-to-flip edges are mapped only after every flip has obtained
            # a logical template. They do not define either flip's ownership.
            if peer in flip_ids:
                continue
            phase=flip_phase(relation,flip.event_id)
            # Older/open flip axes deliberately leave the flip side unmapped.
            # They may inherit a phase only when every explicitly mapped peer
            # agrees; never guess between several sub-generations.
            if phase is None and len(known_phases)==1:
                phase=next(iter(known_phases))
            bucket=phase_buckets[phase]
            if peer in external:
                # An operation outside this WS scope may seed a one-time
                # barrier before the recurring body. It is a boundary source,
                # not a missing periodic operation template.
                bucket['external_seed'] |= not outgoing
                bucket['domains'].append(flip_peer_domain(relation,flip.event_id))
                continue
            if peer not in event_map:
                bucket['missing'].add(peer)
            else:
                same_region=(flip.event_id not in placements or
                             placements.get(flip.event_id)==regions[event_map[peer]])
                if same_region:
                    # A cyclic barrier slot may be connected to a different
                    # source instance on alternating rounds. The stable
                    # topology is its participant actor, not that instance id.
                    bucket['neighbors'].append((outgoing,operations[event_map[peer]].actor,
                                                relation.source_event,relation.target_event,
                                                relation.distance))
                    bucket['domains'].append(flip_peer_domain(relation,flip.event_id))
        for phase,bucket in phase_buckets.items():
            neighbors,domains,missing=(bucket['neighbors'],bucket['domains'],bucket['missing'])
            if missing:
                requirements.append((flip.event_id,'relation_flip_peer_unmapped',
                                     phase,tuple(sorted(missing))))
                continue
            if any(domain is None for domain in domains):
                requirements.append((flip.event_id,'relation_flip_coordinate_missing',phase))
                continue
            is_once=(all(domain.kind=='one_time' for domain in domains) or
                     (bucket['external_seed'] and
                      measure(union_terms(domain.coordinates for domain in domains))==1))
            if flip.event_id in placements:
                region=placements[flip.event_id]
            elif is_once:
                region='pre'
            else:
                region='body'
            storage=getattr(flip,'storage_ref',flip.event_id)
            # Source array slots and a generation's sub-round phase are
            # different facts.  mbarrier slots remain one protocol identity,
            # while a stable phase obtains its own zero-work endpoint.
            slot=getattr(flip,'slot',()) if flip.protocol=='named' else ()
            topology=frozenset((outgoing,actor) for outgoing,actor,*_ in neighbors)
            # Finite generations are separate execution occurrences even when
            # storage, phase and participant topology are identical.
            occurrence = flip.event_id if ':generation:' in flip.event_id else None
            key=(region,storage,slot,flip.threshold,flip.protocol,phase,occurrence)
            audit.append(('flip_group_candidate',flip.event_id,phase,region,storage,slot,
                          flip.threshold,flip.protocol,stable_unique(neighbors),
                          tuple(domains)))
            flip_candidates.append((key,topology,flip,phase,
                                    tuple(domain.coordinates for domain in domains)))

    flip_groups=defaultdict(list)
    candidates_by_key=defaultdict(list)
    for candidate in flip_candidates:
        candidates_by_key[candidate[0]].append(candidate)
    for key,candidates in candidates_by_key.items():
        topologies={candidate[1] for candidate in candidates}
        maximal=tuple(topology for topology in topologies
                      if not any(topology < other for other in topologies))
        for _,topology,flip,phase,domains in candidates:
            compatible=tuple(target for target in maximal if topology <= target)
            if len(compatible)!=1:
                requirements.append((flip.event_id,'relation_flip_topology_ambiguous',phase,
                                     tuple(tuple(sorted(value)) for value in compatible)))
                audit.append(('flip_group_assignment',flip.event_id,phase,'ambiguous',
                              tuple(sorted(topology)),tuple(tuple(sorted(value))
                                                           for value in compatible)))
                continue
            assigned=compatible[0]
            audit.append(('flip_group_assignment',flip.event_id,phase,'assigned',
                          tuple(sorted(topology)),tuple(sorted(assigned))))
            flip_groups[(key,assigned)].append((flip,phase,domains))

    for ((region,_,_,_,_,phase,_),_),records in flip_groups.items():
        domains=[domain for _,_,values in records for domain in values]
        if region=='body' and not exact_interval(domains,minimum,count):
            requirements.append((records[0][0].event_id,'relation_flip_periodic_domain_incomplete'))
            continue
        ids=tuple(flip.event_id for flip,_,_ in records)
        identity=scope_id+':periodic:'+str(len(operations))
        operations[identity]=Operation(identity,ids[0],'protocol','synchronization',
            'barrier_flip','int32',attributes=(('event_semantics','instantaneous'),
                                               ('barrier_phase',str(phase))),
            disposition='control_endpoint')
        regions[identity]=region
        for flip_id,member_phase in ((flip.event_id,p) for flip,p,_ in records):
            flip_event_map[(flip_id,member_phase)]=identity
            dispositions.append(EventDisposition(flip_id,identity,region,'barrier_flip',
                                                  domains=(('phase',member_phase),)))

    grouped=defaultdict(list)
    unresolved_endpoints=set()
    def endpoint(identity,domain):
        if identity not in flip_ids:
            return event_map.get(identity)
        phase=None if domain is None else domain.phase
        mapped=flip_event_map.get((identity,phase))
        if mapped is not None or phase is not None:
            return mapped
        compatible={operation for (event,_),operation in flip_event_map.items()
                    if event==identity}
        return next(iter(compatible)) if len(compatible)==1 else None
    for relation in relations:
        if relation.kind=='empty':
            relation_rows.append(RelationDisposition(relation.relation_ref,'empty'))
            continue
        if relation.source==relation.target and relation.source in flip_ids:
            relation_rows.append(RelationDisposition(relation.relation_ref,'protocol_identity',
                relation.source,relation.target,source_domain=relation.source_domain,
                target_domain=relation.target_domain))
            continue
        if relation.source in external:
            relation_rows.append(RelationDisposition(relation.relation_ref,'external_predecessor',
                relation.source,relation.target,source_domain=relation.source_domain,
                target_domain=relation.target_domain))
            continue
        source=endpoint(relation.source,relation.source_domain)
        target=endpoint(relation.target,relation.target_domain)
        missing=tuple(identity for identity,mapped in (
            (relation.source,source),(relation.target,target)) if mapped is None)
        if missing:
            unresolved_endpoints.update(missing)
            relation_rows.append(RelationDisposition(relation.relation_ref,'unresolved_endpoint',
                relation.source,relation.target,source_domain=relation.source_domain,
                target_domain=relation.target_domain,issues=missing))
            continue
        source_region,target_region=regions[source],regions[target]
        if source_region!=target_region:
            relation_rows.append(RelationDisposition(relation.relation_ref,'serial_boundary',source,target,
                source_domain=relation.source_domain,target_domain=relation.target_domain))
            continue
        if source_region=='body':
            source_flip=relation.source in flip_ids
            target_flip=relation.target in flip_ids
            touches_flip=source_flip or target_flip
            if source_flip and target_flip:
                # P2 has already mapped both barrier-generation axes. Preserve
                # their actual cross-slot / cross-generation distance.
                activation=relation.source_domain
                distance=relation.distance
            elif touches_flip:
                # A solved P2 handoff already carries its distance in the
                # common logical-round coordinate system. Its source domain
                # is therefore the coverage domain, even when that source is
                # a barrier generation. Only control contraction may leave a
                # flip endpoint open; then the ordinary peer supplies a
                # same-round occurrence.
                peer=flip_peer_domain(relation,relation.source if source_flip else relation.target)
                activation=relation.source_domain if relation.source_domain is not None else peer
                distance=relation.distance if relation.distance is not None else (
                    0 if peer is not None else None)
            else:
                activation=relation.source_domain
                distance=relation.distance
            issues=consume_flip_axis_issues(relation,flip_ids)
            if distance is None or issues or activation is None:
                requirements.append((relation.relation_ref,'relation_periodic_distance_unresolved'))
                relation_rows.append(RelationDisposition(relation.relation_ref,'unresolved_domain',source,target,
                    source_domain=relation.source_domain,target_domain=relation.target_domain,
                    issues=issues or ('distance_missing',)))
                continue
            dependency=Dependency(source,relation.source_event,target,relation.target_event,distance)
            grouped[dependency].append(activation.coordinates)
        else:
            dependency=Dependency(source,relation.source_event,target,relation.target_event,0)
            grouped[dependency].append(None)
        relation_rows.append(RelationDisposition(relation.relation_ref,
            'periodic_dependency' if source_region=='body' else 'serial_dependency',source,target,dependency,
            relation.source_domain,relation.target_domain))

    for endpoint in sorted(unresolved_endpoints):
        requirements.append((endpoint,'relation_endpoint_unmapped'))
    grouped,envelope_requirements,envelope_audit=conservative_event_envelopes(grouped)
    requirements.extend(envelope_requirements)
    audit.extend(envelope_audit)
    dependencies=[]
    for dependency,domains in grouped.items():
        if regions[dependency.source]=='body':
            start=minimum+max(0,-dependency.distance)
            size=max(0,count-abs(dependency.distance))
            coverage,detail=periodic_coverage(domains,start,size)
            audit.append(('periodic_coverage',dependency,tuple(domains),coverage,detail))
            if coverage=='boundary_only':
                audit.append(('boundary_only_dependency',dependency,detail))
                continue
            if coverage=='incomplete':
                requirements.append((dependency.source,dependency.target,
                                     'relation_finite_domain_not_periodic'))
                continue
            if coverage=='extrapolated':
                audit.append(('periodic_boundary_extrapolation',dependency,detail))
        dependencies.append(dependency)

    relation_refs={row.relation_ref for row in relation_rows}
    missing_refs={relation.relation_ref for relation in relations}-relation_refs
    requirements.extend((ref,'relation_fragment_unaccounted') for ref in sorted(missing_refs))
    audit.extend((('input_relation_fragments',len(relations)),
                  ('accounted_relation_fragments',len(relation_rows)),
                  ('dependency_count',len(dependencies))))
    return TemplateRelationProjection(tuple(operations.values()),tuple(dispositions),
        tuple(dependencies),tuple(relation_rows),tuple(dict.fromkeys(requirements)),tuple(audit))


def maps(product):
    operations={operation.instance_id:operation for operation in product.operations}
    event_map={row.event_ref:row.operation_ref for row in product.dispositions if row.operation_ref is not None}
    regions={row.operation_ref:row.region for row in product.dispositions if row.operation_ref is not None}
    return operations,event_map,regions
