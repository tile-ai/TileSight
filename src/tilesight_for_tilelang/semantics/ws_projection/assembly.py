"""Assemble WS conversion products through the common Pipeline contract."""
from ..model_facts import Pipeline
from .conversion_contracts import PipelinePlanAssembly
from .template_relations import maps


def assemble_pipeline_plan(scope_id, relations, region_partition=None):
    operations,_,regions=maps(relations)
    requirements=[]
    all_operations=[]
    pipelines={}
    serial_audit=[]
    for region in ('pre','body','post'):
        rows=tuple(operation for identity,operation in operations.items() if regions[identity]==region)
        dependencies=tuple(dependency for dependency in relations.dependencies
                           if regions[dependency.source]==region)
        from ..workload.ws_ledger.conversions import converting_stores
        rows,dependencies,_=converting_stores(rows,dependencies)
        serial=region!='body' and region_partition is not None
        if serial and rows:
            from ..serial_regions import serialize_region
            rows,dependencies,record,pending=serialize_region(rows,dependencies)
            serial_audit.append((region,record))
            requirements.extend(pending)
        all_operations.extend(rows)
        pipelines[region]=Pipeline(scope_id+':'+region,tuple(row.instance_id for row in rows),
            dependencies,serial=serial) if rows else None
    audit=(('regions',tuple((region,0 if pipelines[region] is None else
                            len(pipelines[region].operations)) for region in ('pre','body','post'))),)
    return PipelinePlanAssembly(pipelines['body'],pipelines['pre'],pipelines['post'],
        tuple(all_operations),tuple(serial_audit),tuple(dict.fromkeys(requirements)),audit)
