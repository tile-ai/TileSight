"""Normalize the final operation graph before primitive work binding.

This is the only post-P3 step allowed to change operation identities or
dependency endpoints.
"""
from dataclasses import dataclass, replace
import json


@dataclass(frozen=True)
class NormalizedOperationGraph:
    operations: tuple
    pipelines: tuple
    ledger: tuple = ()


def _reuse_edges(table):
    from ...model_facts import Dependency
    rows = {row.instance_id: row for row in table.operations}
    pipelines = []
    for pipeline in table.pipelines:
        members = set(pipeline.operations)
        edges = list(pipeline.dependencies)
        for identity in pipeline.operations:
            source = dict(rows[identity].attributes).get('reuse_instance')
            if source is not None:
                if source not in members:
                    raise ValueError('reused value lies outside its expression pipeline')
                edges.append(Dependency(source, 'done', identity, 'start', 0))
        pipelines.append(replace(pipeline, dependencies=tuple(dict.fromkeys(edges))))
    return replace(table, pipelines=tuple(pipelines))


def _decompose_converting_copies(table):
    from .program_table.conversions import converting_stores
    from .program_table.decomposition import decompose_operations
    rows = {row.instance_id: row for row in table.operations}
    converted, pipelines, records = [], [], []
    for pipeline in table.pipelines:
        members = tuple(rows[identity] for identity in pipeline.operations)
        members, edges, implementations = decompose_operations(members, pipeline.dependencies)
        operations, edges, audit = converting_stores(members, edges)
        converted.extend(operations)
        records.extend((pipeline.pipeline_id,) + tuple(record) for record in audit)
        records.extend((pipeline.pipeline_id,) + tuple(record) for record in implementations)
        pipelines.append(replace(pipeline,
            operations=tuple(operation.instance_id for operation in operations),
            dependencies=edges))
    ledger = table.ledger
    if records:
        ledger += (('copy_decomposition', json.dumps(records)),)
    return replace(table, operations=tuple(converted), pipelines=tuple(pipelines), ledger=ledger)


def normalize_operation_graph(table):
    """Return the final node/edge inventory consumed by tile-work binding."""
    from .program_table.contracts import ProgramTable
    from .program_table.events import normalize_table_events
    from .program_table.validation import validate_table
    if not isinstance(table, ProgramTable):
        raise TypeError('operation graph normalization requires ProgramDraftTable')
    validate_table(table)
    normalized = normalize_table_events(_decompose_converting_copies(_reuse_edges(table)))
    validate_table(normalized)
    graph = NormalizedOperationGraph(normalized.operations, normalized.pipelines,
                                     normalized.ledger)
    return normalized, graph
