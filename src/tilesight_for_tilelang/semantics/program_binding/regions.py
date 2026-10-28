"""Bind C structure and produced dependencies; never derive costs or accesses."""
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType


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


def bind_regions(composition, sight, operations, *, outer_trip_counts=None, buffers=None, storage_groups=None):
    """Project only supplied primitive bindings; no partial body on missing data.

    ``operations`` is a map from every B/P2 endpoint to one official operation.
    Buffer declarations are per C segment ID or P2 scope ID, for capacity only.
    Empty automatic read/write and actor-sequence fields keep P2/B authoritative.
    """
    from ..scheduling_plan.composition.assembly.contracts import CompositionPlan
    if not isinstance(composition, CompositionPlan):
        raise TypeError('region binding requires CompositionPlan')
    layout = composition.layout
    plans = {p.scope_id: p for p in layout.pipeline_analysis.plans}
    counts, buffers, storage_groups = dict(outer_trip_counts or {}), dict(buffers or {}), dict(storage_groups or {})
    operations = dict(operations)
    expected = set(composition.analysis.consumed_instances)
    expected.update(e.endpoint_id for p in plans.values() for e in p.endpoints)
    requirements = list(composition.target_requirements)
    requirements.extend((i, 'operation_binding_missing') for i in sorted(expected - operations.keys()))
    requirements.extend((i, 'operation_binding_unowned') for i in sorted(operations.keys() - expected))
    official_ids = [op.op_id for op in operations.values()]
    if len(official_ids) != len(set(official_ids)):
        raise ValueError('official operation IDs must be unique across all regions')
    for identity, op in operations.items():
        if op.reads or op.writes:
            raise ValueError('binding must not request automatic buffer flow: ' + identity)
    for loop in layout.loops.values():
        if loop.p2_scope_ref:
            p = plans[loop.p2_scope_ref]
            count = p.cross_round.trip_count if p.cross_round else None
            if p.same_round is None or p.cross_round is None:
                requirements.append((loop.loop_id, 'pipeline_relation_product_missing'))
            if p.deferred_instances or p.deferred_regions:
                requirements.append((loop.loop_id, 'pipeline_deferred_content'))
        else:
            count = counts.get(loop.loop_id)
        if type(count) is not int or count < 0:
            requirements.append((loop.loop_id, 'numeric_trip_count_missing'))
    valid_declarations = set(composition.segments) | set(plans)
    if set(buffers) - valid_declarations or set(storage_groups) - valid_declarations:
        raise ValueError('declarations reference an unknown pipeline')
    outer_ids = {l.loop_id for l in layout.loops.values() if not l.p2_scope_ref}
    if set(counts) - outer_ids:
        raise ValueError('outer trip count references an unknown outer loop')
    ids = MappingProxyType({i: op.op_id for i, op in operations.items()})
    if requirements:
        return RegionBinding(None, ids, MappingProxyType({}), requirements=tuple(requirements))
    names, empty = {}, []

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
            buffers=tuple(buffers.get(identity, ())), storage_groups=tuple(storage_groups.get(identity, ())),
            dependencies=tuple(constraints), stages=stages)

    def region(node):
        identity = name(node.region_id)
        if node.kind == 'sequence':
            children = tuple(body for _, child in node.children if (body := region(child)) is not None)
            if not children:
                empty.append(node.region_id)
                return None
            return sight.Sequence(children, name=identity)
        if node.kind == 'segment':
            segment = composition.segments[node.reference]
            body = pipeline(segment.segment_id, segment.instance_ids, segment.dependencies)
            return sight.Loop(identity, 1, body) if body is not None else None
        if node.kind in ('analyzed_loop', 'outer_loop'):
            loop = layout.loops[node.reference]
            if loop.p2_scope_ref:
                p = plans[loop.p2_scope_ref]
                body = pipeline(p.scope_id, tuple(e.endpoint_id for e in p.endpoints),
                    (*p.same_round.relations, *p.cross_round.relations), p.node.stages)
                count = p.cross_round.trip_count
            else:
                if len(node.children) != 1 or node.children[0][0] != 'body':
                    raise ValueError('outer loop must have one reconstructed body')
                body = region(node.children[0][1])
                count = counts[loop.loop_id]
            if body is None:
                empty.append(node.region_id)
                return None
            return sight.Loop(identity, count, body)
        # Preflight records known deferred/group requirements. No fallback.
        raise ValueError('unprojected C region: ' + node.kind)

    body = region(composition.root)
    return RegionBinding(body, ids, MappingProxyType(names), tuple(empty))
