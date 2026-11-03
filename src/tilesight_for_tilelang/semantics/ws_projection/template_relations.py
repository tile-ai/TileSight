"""Rebind solved P2 relations to logical WS operation templates."""
from collections import defaultdict
from dataclasses import replace

from ..model_facts import Operation, Dependency
from .conversion_contracts import EventDisposition, RelationDisposition, TemplateRelationProjection
from .operation_templates import maps
from .work import union_terms, measure


def exact_interval(domains, first, count):
    if any(series.count and (series.first < first or series.last >= first+count) for series in domains):
        return False
    return measure(union_terms(domains)) == count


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

    flip_groups=defaultdict(list)
    for flip in flips:
        touching=[relation for relation in relations
                  if relation.kind!='empty' and flip.event_id in (relation.source,relation.target)]
        if not touching:
            continue
        neighbors,domains,missing=[],[],set()
        for relation in touching:
            outgoing=relation.source==flip.event_id
            peer=relation.target if outgoing else relation.source
            if peer not in event_map:
                missing.add(peer)
            else:
                if flip.event_id not in placements or placements.get(flip.event_id)==regions[event_map[peer]]:
                    neighbors.append((outgoing,event_map[peer],relation.source_event,
                                      relation.target_event,relation.distance))
            domains.append(relation.source_domain if outgoing else relation.target_domain)
        if missing:
            requirements.append((flip.event_id,'relation_flip_peer_unmapped',tuple(sorted(missing))))
            continue
        if any(domain is None for domain in domains):
            requirements.append((flip.event_id,'relation_flip_coordinate_missing'))
            continue
        is_once=all(domain.kind=='one_time' for domain in domains)
        if flip.event_id in placements:
            region=placements[flip.event_id]
        elif is_once and touching:
            peer=touching[0].target if touching[0].source==flip.event_id else touching[0].source
            region=regions[event_map[peer]]
        else:
            region='body'
        key=(region,flip.threshold,flip.protocol,tuple(sorted(set(neighbors))))
        flip_groups[key].append((flip,tuple(domain.coordinates for domain in domains)))

    for (region,_,_,_),records in flip_groups.items():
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
            if relation.distance is None or relation.issues:
                requirements.append((relation.relation_ref,'relation_periodic_distance_unresolved'))
                relation_rows.append(RelationDisposition(relation.relation_ref,'unresolved_domain',source,target,
                    source_domain=relation.source_domain,target_domain=relation.target_domain,
                    issues=relation.issues or ('distance_missing',)))
                continue
            dependency=Dependency(source,relation.source_event,target,relation.target_event,relation.distance)
            grouped[dependency].append(relation.source_domain.coordinates)
        else:
            dependency=Dependency(source,relation.source_event,target,relation.target_event,0)
            grouped[dependency].append(None)
        relation_rows.append(RelationDisposition(relation.relation_ref,
            'periodic_dependency' if source_region=='body' else 'serial_dependency',source,target,dependency,
            relation.source_domain,relation.target_domain))

    for endpoint in sorted(unresolved_endpoints):
        requirements.append((endpoint,'relation_endpoint_unmapped'))
    dependencies=[]
    for dependency,domains in grouped.items():
        if regions[dependency.source]=='body':
            start=minimum+max(0,-dependency.distance)
            size=max(0,count-abs(dependency.distance))
            complete=exact_interval(domains,start,size)
            audit.append((dependency,tuple(domains),complete))
            if not complete:
                requirements.append((dependency.source,dependency.target,
                                     'relation_finite_domain_not_periodic'))
                continue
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
