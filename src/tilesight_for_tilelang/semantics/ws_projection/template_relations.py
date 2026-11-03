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
    flip_ids={flip.event_id for flip in flips}
    for flip in flips:
        touching=[relation for relation in relations
                  if relation.kind!='empty' and flip.event_id in (relation.source,relation.target)
                  and not relation.source==relation.target==flip.event_id]
        if not touching:
            continue
        neighbors,domains,missing=[],[],set()
        external_seed=False
        for relation in touching:
            outgoing=relation.source==flip.event_id
            peer=relation.target if outgoing else relation.source
            # Flip-to-flip edges are mapped only after every flip has obtained
            # a logical template. They do not define either flip's ownership.
            if peer in flip_ids:
                continue
            if peer in external:
                # An operation outside this WS scope may seed a one-time
                # barrier before the recurring body. It is a boundary source,
                # not a missing periodic operation template.
                external_seed |= not outgoing
                domains.append(flip_peer_domain(relation,flip.event_id))
                continue
            if peer not in event_map:
                missing.add(peer)
            else:
                same_region=(flip.event_id not in placements or
                             placements.get(flip.event_id)==regions[event_map[peer]])
                if same_region:
                    # A cyclic barrier slot may be connected to a different
                    # source instance on alternating rounds. The stable
                    # topology is its participant actor, not that instance id.
                    neighbors.append((outgoing,operations[event_map[peer]].actor,
                                      relation.source_event,relation.target_event,
                                      relation.distance))
                    domains.append(flip_peer_domain(relation,flip.event_id))
        if missing:
            requirements.append((flip.event_id,'relation_flip_peer_unmapped',tuple(sorted(missing))))
            continue
        if any(domain is None for domain in domains):
            requirements.append((flip.event_id,'relation_flip_coordinate_missing'))
            continue
        is_once=(all(domain.kind=='one_time' for domain in domains) or
                 (external_seed and
                  measure(union_terms(domain.coordinates for domain in domains))==1))
        if flip.event_id in placements:
            region=placements[flip.event_id]
        elif is_once:
            region='pre'
        else:
            region='body'
        storage=getattr(flip,'storage_ref',flip.event_id)
        # mbarrier array slots are phases of one recurring protocol. Named
        # barrier numbers are distinct synchronization objects and must not be
        # merged merely because their participant topology is equal.
        slot=getattr(flip,'slot',()) if flip.protocol=='named' else ()
        topology=frozenset((outgoing,actor) for outgoing,actor,*_ in neighbors)
        key=(region,storage,slot,flip.threshold,flip.protocol)
        audit.append(('flip_group_candidate',flip.event_id,region,storage,slot,
                      flip.threshold,flip.protocol,stable_unique(neighbors),
                      tuple(domains)))
        flip_candidates.append((key,topology,flip,
                                tuple(domain.coordinates for domain in domains)))

    flip_groups=defaultdict(list)
    candidates_by_key=defaultdict(list)
    for candidate in flip_candidates:
        candidates_by_key[candidate[0]].append(candidate)
    for key,candidates in candidates_by_key.items():
        topologies={candidate[1] for candidate in candidates}
        maximal=tuple(topology for topology in topologies
                      if not any(topology < other for other in topologies))
        for _,topology,flip,domains in candidates:
            compatible=tuple(target for target in maximal if topology <= target)
            if len(compatible)!=1:
                requirements.append((flip.event_id,'relation_flip_topology_ambiguous',
                                     tuple(tuple(sorted(value)) for value in compatible)))
                audit.append(('flip_group_assignment',flip.event_id,'ambiguous',
                              tuple(sorted(topology)),tuple(tuple(sorted(value))
                                                           for value in compatible)))
                continue
            assigned=compatible[0]
            audit.append(('flip_group_assignment',flip.event_id,'assigned',
                          tuple(sorted(topology)),tuple(sorted(assigned))))
            flip_groups[(key,assigned)].append((flip,domains))

    for ((region,_,_,_,_),_),records in flip_groups.items():
        domains=[domain for _,values in records for domain in values]
        if region=='body' and not exact_interval(domains,minimum,count):
            requirements.append((records[0][0].event_id,'relation_flip_periodic_domain_incomplete'))
            continue
        ids=tuple(flip.event_id for flip,_ in records)
        add(ids,region,Operation(ids[0],ids[0],'protocol','synchronization','barrier_flip','int32',
            attributes=(('event_semantics','instantaneous'),),disposition='control_endpoint'))

    grouped=defaultdict(list)
    unresolved_endpoints=set()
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
        missing=tuple(identity for identity in (relation.source,relation.target) if identity not in event_map)
        if missing:
            unresolved_endpoints.update(missing)
            relation_rows.append(RelationDisposition(relation.relation_ref,'unresolved_endpoint',
                relation.source,relation.target,source_domain=relation.source_domain,
                target_domain=relation.target_domain,issues=missing))
            continue
        source,target=event_map[relation.source],event_map[relation.target]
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
