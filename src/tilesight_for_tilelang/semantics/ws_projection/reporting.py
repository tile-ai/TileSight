"""Detached finite-projection audit, separate from timing readiness."""
from collections import Counter
from ...progress import fact


def mapping_report(mapping):
    return fact(dict(schema='tilesight-ws-finite-projection/v1',scope_id=mapping.scope_id,
        status=mapping.status,projection_status=mapping.projection_status,
        upstream_dependency_status=mapping.upstream_status,
        upstream_readiness=mapping.upstream_readiness,upstream_findings=mapping.upstream_findings,
        representation='finite_validation_graph',
        timing_projection='not_applied',workload_allocation='not_applied; source_references_only',
        summary=dict(instances=len(mapping.instances),edges=len(mapping.edges),
            relation_families=len(mapping.relations),kinds=dict(Counter(i.kind for i in mapping.instances))),
        instances=mapping.instances,edges=mapping.edges,relations=mapping.relations,
        initial_satisfactions=mapping.initial_satisfactions,assumptions=mapping.assumptions,issues=mapping.issues))
