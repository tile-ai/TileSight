"""Mechanical S6 placement to detached Loop/Sequence/Pipeline translation."""
from dataclasses import dataclass
from ...semantics.model_facts import Pipeline, Dependency
from ...semantics.scheduling_plan.composition.program_table.contracts import Region


def integer(fact):
    if getattr(fact, 'state', None) != 'known':
        return None
    value = fact.value
    return int(value) if type(value) is int or type(value).__name__ == 'IntImm' else None


@dataclass(frozen=True)
class Structure:
    root: Region
    pipelines: tuple
    event_regions: dict
    enclosing_axes: dict
    requirements: tuple


def translate(placement, regions):
    """The signature deliberately excludes Module and WS preparations."""
    pipelines, owners, axes, requirements = [], {}, {}, []
    serial = 0
    def walk(node, enclosing=()):
        nonlocal serial
        identity = 'assembly:' + str(serial); serial += 1
        kind = node['kind']
        if kind == 'region':
            if node.get('items'):
                raise ValueError('common region placement must be a leaf: ' + node['region_ref'])
            source = regions[node['region_ref']]
            requirements.extend((r['owner'], r['code']) for r in source.requirements)
            count = integer(source.axis['extent']) if source.kind == 'pipeline' and source.axis else 1
            if count == 0 or not source.events:
                return Region(identity, 'sequence')
            if count is None or count < 0:
                requirements.append((source.region_id, 'assembly_trip_count_unresolved'))
            if source.kind not in ('pipeline', 'segment'):
                requirements.append((source.region_id, 'assembly_region_kind_unresolved'))
                return Region(identity, 'deferred')
            retained = enclosing + ((source.axis,) if source.kind == 'pipeline' and source.axis else ())
            for eid in source.events:
                if eid in owners:
                    raise ValueError('event belongs to multiple regions: ' + eid)
                owners[eid], axes[eid] = source.region_id, retained
            edges = tuple(Dependency(e.source, e.source_event, e.target, e.target_event, e.distance)
                          for e in source.constraints)
            if source.execution_mode not in ('dependency_graph', 'sequence'):
                requirements.append((source.region_id, 'assembly_execution_mode_unresolved'))
            sequential = source.execution_mode == 'sequence'
            pipelines.append(Pipeline(source.region_id, tuple(source.events), edges, serial=sequential))
            body = Region(identity + '/body', 'serial' if sequential else 'pipeline', pipeline=source.region_id)
            coordinate = source.axis['axis_id'] if source.kind == 'pipeline' and source.axis else None
            return Region(identity, 'loop', (body,), trip_count=count, coordinate_ref=coordinate)
        if kind == 'serial_loop':
            axis = node.get('axis')
            count = integer(axis['extent']) if axis else None
            if count == 0:
                return Region(identity, 'sequence')
            if count is None or count < 0:
                requirements.append((node['source_node_ref'], 'assembly_trip_count_unresolved'))
            body = Region(identity + '/body', 'sequence', tuple(walk(c, enclosing + ((axis,) if axis else ()))
                           for c in node.get('items', ())))
            return Region(identity, 'loop', (body,), trip_count=count,
                          coordinate_ref=axis['axis_id'] if axis else None)
        children = node.get('items', ())
        if kind == 'deferred_ws' or kind == 'branch' and len(children) > 1:
            requirements.append((node['source_node_ref'], 'assembly_placement_unresolved'))
            return Region(identity, 'deferred')
        if kind not in ('sequence', 'branch', 'scope', 'block', 'block_realize', 'attr', 'allocate', 'let', 'root'):
            requirements.append((node.get('source_node_ref', identity), 'assembly_placement_kind:' + kind))
            return Region(identity, 'deferred')
        return Region(identity, 'sequence', tuple(walk(c, enclosing) for c in children))
    root = walk(placement)
    return Structure(root, tuple(pipelines), owners, axes, tuple(dict.fromkeys(requirements)))
