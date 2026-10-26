"""Qualified ordinary candidates to event constraints, not backend scheduling."""
from .contracts import DependencyRelation
from .regional import participant_intersection
from ...progress import fact
from ..operations import TILE_FAMILIES, _op_name
from ..access_effects import clear_schema


def _copy(endpoint):
    return (endpoint.site.kind == 'call' and
            TILE_FAMILIES.get(_op_name(endpoint.site.expression), (None,))[0] == 'copy')


def _data_event(endpoint, point):
    """Interpret a data event, not evidence of a compiler-inserted wait.

    For copy, completion means the transfer has completed (including reads),
    not that its submission instruction returned. Start is the beginning of
    the target operation; it does not require that operation to be synchronous.
    Other call families retain their existing, separate interpretation gap.
    """
    if _copy(endpoint):
        return 'copy_transfer_complete' if point == 'completion' else 'copy_operation_start'
    if endpoint.site.kind == 'call' and clear_schema(endpoint.site.name, len(endpoint.site.expression.args)):
        return 'tile_operation_' + point
    if endpoint.site.kind != 'call' or _op_name(endpoint.site.expression) == 'tl.tileop.fill':
        return 'operation_' + point
    return None


def boundary_selectors(source, target, nodes):
    axes = [[a for a in e.node.context.axes if a.execution in ('temporal', 'parallel_element', 'serial_element')]
            for e in (source, target)]
    common = 0
    for a, b in zip(*axes):
        if a.source != b.source or not a.variable.same_as(b.variable):
            break
        common += 1
    result = []
    for side, endpoint, group in zip(('source', 'target'), (source, target), axes):
        for axis in group[common:]:
            matches = [n for n in nodes if n.loop is not None and n.source == axis.source
                       and endpoint.node.occurrence[:len(n.occurrence)] == n.occurrence]
            if len(matches) != 1:
                return None
            loop = matches[0]
            result.append(dict(side=side, scope=axis.source.node_id, occurrence=list(loop.occurrence),
                selector='all_executed_instances', execution=axis.execution,
                minimum=fact(loop.loop.minimum), extent=fact(loop.loop.extent),
                retained_outer_axes=[a.source.node_id for a in group[:common]],
                activation=fact(loop.context.predicates)))
    return tuple(result)


def project_conflict(conflict, source, target, nodes, identity):
    c = conflict
    if c.ordering is None:
        return None, 'ordering_unresolved'
    status, common = participant_intersection(c.source.participants, c.target.participants)
    synchronized = c.ordering.applicability == 'all_participants' and c.ordering.synchronization is not None
    if status != 'overlap' and not synchronized:
        return None, 'participant_relation_unresolved'
    selectors = boundary_selectors(source, target, nodes)
    if selectors is None:
        return None, 'scope_boundary_unresolved'
    shared = not c.source.event.private and not c.target.event.private
    singleton = common is not None and all(b - a == 1 for a, b in common.bounds)
    if selectors and c.kind == 'WAW' and shared and not singleton:
        return None, 'cross_loop_shared_waw_deferred'
    source_event = _data_event(source, 'completion')
    target_event = _data_event(target, 'start')
    if selectors and (source_event is None or target_event is None):
        return None, 'scope_async_completion_unresolved'
    copy_event = {}
    if _copy(source) or _copy(target) or any(e is not None and e.startswith('tile_operation_')
                                          for e in (source_event, target_event)):
        copy_event = dict(source_event_basis=source_event, target_event_basis=target_event,
                          constraint_basis='required_data_order', synchronization_validation='not_assessed',
                          source_completion_scope='whole_operation')
    precise = (not selectors and c.overlap.certainty in ('exact', 'contained') and (not shared or singleton or synchronized)
               and not (c.source.event.may_read or c.target.event.may_read or c.source.optional or c.target.optional))
    relation = DependencyRelation(identity, source.endpoint_id, target.endpoint_id,
        'completion', 'start', c.kind, 'scope_boundary' if selectors else 'same_execution',
        'precise' if precise else 'conservative',
        'ordinary_data_constraint' if not selectors else 'ordinary_scope_conservative_constraint',
        conditions=(dict(source_participants=fact(c.source.participants),
            target_participants=fact(c.target.participants), common_participants=fact(common),
            source_choices=fact(c.source.conditions), target_choices=fact(c.target.conditions),
            source_may_read=c.source.event.may_read, target_may_read=c.target.event.may_read,
            source_optional=c.source.optional, target_optional=c.target.optional,
            geometry=c.overlap.certainty, observed_compiler_sync=False, **copy_event,
            synchronization_endpoint=c.ordering.synchronization,
            source_predicates=fact(source.node.context.predicates), target_predicates=fact(target.node.context.predicates)),),
        boundaries=selectors)
    return relation, None
