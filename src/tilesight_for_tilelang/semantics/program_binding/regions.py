"""Mechanical region emission from a closed V2 table."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class BindingIndex:
    region_ids: object


def build_binding_index(table):
    names = {}

    def visit(node):
        names.setdefault(node.region_id, 'region_' + str(len(names)))
        for child in node.children:
            visit(child)

    visit(table.root)
    return BindingIndex(MappingProxyType(names))


def operation_loop_axes(table):
    """Diagnostic view retained for reports/tests; emitters use tagged V2 coordinates."""
    index = build_binding_index(table)
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    result = {}

    def visit(node, axes):
        if node.kind == 'loop' and node.coordinate_ref:
            axes = {**axes, node.coordinate_ref: index.region_ids[node.region_id]}
        if node.kind in ('pipeline', 'serial'):
            for identity in pipelines[node.pipeline].operations:
                result[identity] = axes
        for child in node.children:
            visit(child, axes)

    visit(table.root, {})
    return result


@dataclass(frozen=True)
class RegionBinding:
    body: object
    operation_ids: object
    region_ids: object
    empty_regions: tuple = ()
    requirements: tuple = ()

    @property
    def status(self):
        return 'pending' if self.requirements else 'empty' if self.body is None else 'bound'


def emit_regions(table, sight, operations, index):
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    operations = dict(operations)
    official_ids = [op.op_id for op in operations.values()]
    if len(official_ids) != len(set(official_ids)):
        raise ValueError('official operation IDs must be unique across all regions')
    for identity, operation in operations.items():
        if operation.reads or operation.writes:
            raise ValueError('binding must not request automatic buffer flow: ' + identity)
    ids = MappingProxyType({identity: operation.op_id for identity, operation in operations.items()})
    empty = []

    def pipeline(identity, instance_ids, edges, stages=None):
        if not instance_ids:
            empty.append(identity)
            return None
        actors = defaultdict(list)
        for instance in instance_ids:
            operation = operations[instance]
            actors[operation.actor].append(operation)
        constraints = tuple(sight.Dependency(
            sight.EventRef(ids[edge.source], edge.source_event),
            sight.EventRef(ids[edge.target], edge.target_event), distance=edge.distance)
            for edge in edges)
        return sight.Pipeline(tuple(sight.Actor(actor, tuple(rows), sequence=())
                                    for actor, rows in actors.items()),
                              dependencies=constraints, stages=stages)

    def region(node):
        identity = index.region_ids[node.region_id]
        if node.kind == 'sequence':
            children = tuple(body for child in node.children if (body := region(child)) is not None)
            if not children:
                empty.append(node.region_id)
                return None
            return sight.Sequence(children, name=identity)
        if node.kind == 'pipeline':
            value = pipelines[node.pipeline]
            return pipeline(value.pipeline_id, value.operations, value.dependencies, value.stages)
        if node.kind == 'serial':
            value = pipelines[node.pipeline]
            if not value.operations:
                empty.append(node.region_id)
                return None
            return sight.Sequence(tuple(operations[i] for i in value.operations), name=identity)
        if node.kind == 'loop':
            body = region(node.children[0])
            if body is None:
                empty.append(node.region_id)
                return None
            return sight.Loop(identity, node.trip_count, body)
        raise ValueError('unprojected P3 region: ' + node.kind)

    body = region(table.root)
    return RegionBinding(body, ids, index.region_ids, tuple(empty))


# Structural-only compatibility for diagnostic callers that still inspect a
# V1 draft.  The production analyze path never calls this wrapper.
def bind_regions(table, sight, operations):
    from ..scheduling_plan.composition.program_table.contracts import ProgramTable, AnalyzableProgramTable
    if isinstance(table, AnalyzableProgramTable):
        from ..scheduling_plan.composition.program_table.validation import validate_analyzable_table
        validate_analyzable_table(table)
        return emit_regions(table, sight, operations, build_binding_index(table))
    if not isinstance(table, ProgramTable):
        raise TypeError('region binding requires a program table')
    from ..scheduling_plan.composition.program_table.validation import validate_table
    validate_table(table, require_work=False)
    operations = dict(operations)
    expected = {identity for pipeline in table.pipelines for identity in pipeline.operations}
    requirements = list(table.requirements)
    requirements.extend((identity, 'operation_binding_missing')
                        for identity in sorted(expected - operations.keys()))
    requirements.extend((identity, 'operation_binding_unowned')
                        for identity in sorted(operations.keys() - expected))
    official_ids = [operation.op_id for operation in operations.values()]
    if len(official_ids) != len(set(official_ids)):
        raise ValueError('official operation IDs must be unique across all regions')
    for identity, operation in operations.items():
        if operation.reads or operation.writes:
            raise ValueError('binding must not request automatic buffer flow: ' + identity)
    ids = MappingProxyType({identity: operation.op_id for identity, operation in operations.items()})
    if requirements:
        return RegionBinding(None, ids, MappingProxyType({}), requirements=tuple(requirements))
    from dataclasses import replace
    pipelines = tuple(replace(pipeline, dependencies=tuple(dict.fromkeys(pipeline.dependencies)))
                      for pipeline in table.pipelines)
    return emit_regions(replace(table, pipelines=pipelines), sight, operations,
                        build_binding_index(table))
