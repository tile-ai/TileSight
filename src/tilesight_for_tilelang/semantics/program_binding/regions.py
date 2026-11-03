"""Bind C structure and produced dependencies; never derive costs or accesses."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType


def region_names(root):
    names = {}
    def visit(node):
        names.setdefault(node.region_id, 'region_' + str(len(names)))
        for child in node.children:
            visit(child)
    visit(root)
    return names


def operation_loop_axes(table):
    """Resolve coordinate references within each operation's enclosing regions."""
    names = region_names(table.root)
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    result = {}
    def visit(node, axes):
        if node.kind == 'loop' and node.coordinate_ref:
            axes = {**axes, node.coordinate_ref: names[node.region_id]}
        if node.kind in ('pipeline','serial'):
            for identity in pipelines[node.pipeline].operations:
                result[identity] = axes
        for child in node.children:
            visit(child, axes)
    visit(table.root, {})
    return result


@dataclass(frozen=True)
class RegionBinding:
    body: object
    operation_ids: object  # instance -> official op ID
    region_ids: object  # C region -> official region ID
    empty_regions: tuple = ()
    requirements: tuple = ()

    @property
    def status(self):
        return 'pending' if self.requirements else 'empty' if self.body is None else 'bound'


def bind_regions(table, sight, operations):
    """Project a detached P3 table; costs and relations are already resolved."""
    from ..scheduling_plan.composition.program_table.contracts import ProgramTable
    if not isinstance(table, ProgramTable):
        raise TypeError('region binding requires ProgramTable')
    from ..scheduling_plan.composition.program_table.validation import validate_table
    validate_table(table, require_work=False)
    pipelines = {p.pipeline_id: p for p in table.pipelines}
    operations = dict(operations)
    expected = {i for p in table.pipelines for i in p.operations}
    requirements = list(table.requirements)
    requirements.extend((i, 'operation_binding_missing') for i in sorted(expected - operations.keys()))
    requirements.extend((i, 'operation_binding_unowned') for i in sorted(operations.keys() - expected))
    official_ids = [op.op_id for op in operations.values()]
    if len(official_ids) != len(set(official_ids)):
        raise ValueError('official operation IDs must be unique across all regions')
    for identity, op in operations.items():
        if op.reads or op.writes:
            raise ValueError('binding must not request automatic buffer flow: ' + identity)
    ids = MappingProxyType({i: op.op_id for i, op in operations.items()})
    if requirements:
        return RegionBinding(None, ids, MappingProxyType({}), requirements=tuple(requirements))
    names, empty = region_names(table.root), []

    def name(identity):
        if identity not in names:
            names[identity] = 'region_' + str(len(names))
        return names[identity]

    def pipeline(identity, instance_ids, edges, stages=None):
        if not instance_ids:
            if edges:
                raise ValueError('empty pipeline has event constraints')
            empty.append(identity)
            return None
        actors = defaultdict(list)
        for instance in instance_ids:
            op = operations[instance]
            actors[op.actor].append(op)
        constraints, seen = [], set()
        members = set(instance_ids)
        for edge in edges:
            if edge.source not in members or edge.target not in members:
                raise ValueError('pipeline edge endpoint lies outside its scope')
            key = (edge.source, edge.source_event, edge.target, edge.target_event, edge.distance)
            if key in seen:
                continue
            seen.add(key)
            constraints.append(sight.Dependency(sight.EventRef(ids[edge.source], edge.source_event),
                sight.EventRef(ids[edge.target], edge.target_event), distance=edge.distance))
        return sight.Pipeline(tuple(sight.Actor(actor, tuple(ops), sequence=()) for actor, ops in actors.items()),
            dependencies=tuple(constraints), stages=stages)

    def region(node):
        identity = name(node.region_id)
        if node.kind == 'sequence':
            children = tuple(body for child in node.children if (body := region(child)) is not None)
            if not children:
                empty.append(node.region_id)
                return None
            return sight.Sequence(children, name=identity)
        if node.kind == 'pipeline':
            p = pipelines[node.pipeline]
            return pipeline(p.pipeline_id, p.operations, p.dependencies, p.stages)
        if node.kind == 'serial':
            p = pipelines[node.pipeline]
            if not p.operations:
                empty.append(node.region_id)
                return None
            return sight.Sequence(tuple(operations[i] for i in p.operations),name=identity)
        if node.kind == 'loop':
            if len(node.children) != 1:
                raise ValueError('loop must have one body')
            body = region(node.children[0])
            if body is None:
                empty.append(node.region_id)
                return None
            return sight.Loop(identity, node.trip_count, body)
        raise ValueError('unprojected P3 region: ' + node.kind)

    body = region(table.root)
    return RegionBinding(body, ids, MappingProxyType(names), tuple(empty))
