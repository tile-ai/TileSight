"""Detached diagnostic artifacts; never input to relation inference."""
from collections import Counter

from ...progress import fact
from ..access_descriptions import access_inventory_report
from ..structure_queries import structure_query_report


def dependency_report(result):
    inventory = access_inventory_report(tuple(e.site for e in result.endpoints))
    endpoints = []
    for endpoint, operation in zip(result.endpoints, inventory):
        operation.update(endpoint_id=endpoint.endpoint_id, context_ref=endpoint.context_ref,
                         issuer_ref=endpoint.issuer_ref, issuer_status=endpoint.issuer_status,
                         activation_status=endpoint.node.status,
                         activation_predicates=fact(endpoint.node.context.predicates),
                         event_point=None)
        for access, reference in zip(operation['accesses'], endpoint.access_refs):
            access['access_ref'] = reference
        endpoints.append(operation)
    structure = result.structure
    relation = dict(execution_status=result.relation_status, reason=result.relation_reason)
    projection = result.access_projection
    ordinary = result.ordinary or {}
    access_queries = dict(execution_status=projection.execution_status, reason=projection.reason,
                          access_count=len(projection.accesses))
    return dict(schema='tilesight-dependency-stage/v1', schema_version=1,
        summary=dict(stage='dependencies', execution_status='completed',
                     coverage_status=result.coverage_status, operation_count=len(endpoints),
                     relation_count=len(result.relations), relation_analysis=relation,
                     ordinary_routing=ordinary.get('routing'),
                     data_candidate_count=len(ordinary.get('candidates', ())),
                     access_queries=access_queries,
                     diagnostic_codes=dict(Counter(i.code for i in result.issues)),
                     ws_group_count=len(structure.ws_groups),
                     thread_partition_count=sum(p.status == 'thread_partition' for p in structure.partitions)),
        relation_analysis=relation, endpoints=endpoints, relations=fact(result.relations),
        ordinary=fact(ordinary),
        scalar_accesses=fact(result.scalar_accesses),
        access_queries=dict(**access_queries,
            accesses=[dict(endpoint_id=a.endpoint_id, access_ref=a.access_ref,
                           offsets=fact(a.offsets), extents=fact(a.extents), predicate=fact(a.predicate),
                           effect_selectors=fact(a.effect_selectors))
                      for a in projection.accesses],
            queries=structure_query_report(projection.queries) if projection.queries is not None else None),
        issues=fact(result.issues),
        thread_partitions=[dict(source=p.source.node_id, occurrence=list(p.occurrence), status=p.status,
                                compiler_ws_scope=None if p.compiler_ws_scope is None else p.compiler_ws_scope.node_id)
                           for p in structure.partitions],
        ws_groups=[dict(marker=g.marker.node_id, occurrence=list(g.marker_occurrence),
                        partitions=[dict(source=n.source.node_id, occurrence=list(n.occurrence)) for n in g.partitions],
                        common=[dict(source=n.source.node_id, occurrence=list(n.occurrence)) for n in g.common])
                   for g in structure.ws_groups],
        inherited_context=dict(structure_coverage_status=structure.coverage_status,
                               structure_issues=fact(structure.issues),
                               missing_sources=[s.node_id for s in structure.missing_sources]))
