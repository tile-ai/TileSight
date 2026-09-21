"""Acceptance boundary between transfer requests and compiled completion facts.

Work remains inspectable. Until compiled origin evidence is connected, these
requests cannot authorize a complete synchronization, schedule or latency.
"""

from tilesight_for_tilelang.model.semantics.catalog.async_copy import is_managed_async_copy
from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface
from tilesight_for_tilelang.model.semantics.catalog.tma import tma_emits_arrival


def request_gap(operation) -> str | None:
    """Return the missing proof for one operation, independently of reachability."""
    if operation is None:
        return None
    if is_managed_async_copy(operation):
        return "managed_copy_actual_completion_unproved"
    surface = resolve_call_surface(operation.call_identity or "")
    if (surface and surface.synchronization_protocol == "tma_submit"
            and tma_emits_arrival(operation)):
        return "tma_bundled_arrival_unproved"
    return None


def unproved_transfer_requests(source, *, parameter_bindings=None,
                               scalar_buffer_values=None) -> tuple[tuple[str, str], ...]:
    """Check all possible CTA executions; exclude only proved inactive requests.

    A prepared tree's truth/extent facts belong to its saved input context.
    Changing that context requires preparing the original source again.
    """
    from tilesight_for_tilelang.model.queries.semantics import SourceSemanticIndex
    from tilesight_for_tilelang.model.work.source import resolve_source_integer_bindings

    semantic = source.bundle.semantic
    requests = tuple((op, gap) for op in semantic.operations
                     if (gap := request_gap(op)) is not None)
    if not requests:
        return ()
    index = SourceSemanticIndex(semantic)
    axis_names = {name for axis in semantic.axes for name in (axis.name, axis.name.lower())}
    if axis_names.intersection(parameter_bindings or {}):
        return tuple((op.id, "transfer_request_external_axis_binding_unsupported")
                     for op, _ in requests)
    details = index.regions[semantic.root_region_id].source.details
    if details.get("workload_value_schema") == "1":
        stored = details.get("workload_parameters", {})
        if (scalar_buffer_values or any(key not in stored or stored[key] != value
                for key, value in (parameter_bindings or {}).items())):
            return tuple((op.id, "transfer_request_context_requires_reprepare")
                         for op, _ in requests)
    bindings = resolve_source_integer_bindings(
        semantic, dict(parameter_bindings or {}), scalar_buffer_values)
    # Do not turn one thread/CTA/iteration into a proof for the whole launch.
    # The legacy binding helper also supplies single-iteration axis names.
    integers = {key: value for key, value in bindings.items()
                if type(value) in (int, bool) and key not in axis_names}

    def zero_trip(region_id):
        for ancestor in index.ancestor_ids[region_id]:
            axis = index.axes.get(index.regions[ancestor].loop_axis_id)
            if axis is None:
                continue
            if axis.extent == 0:
                return True
            expression = axis.source.details.get("extent_expr_id")
            if expression is None:
                expression = next((loop.trip_count_expr_id for loop in semantic.loops
                                   if loop.axis_id == axis.id), None)
            if expression is not None:
                try:
                    if index.evaluate_expression(expression, integers) == 0:
                        return True
                except (ValueError, ArithmeticError):
                    pass  # Unknown is not proof of inactivity.
        return False

    return tuple((op.id, gap) for op, gap in requests
                 if index.region_enabled(op.region_id, integers) and not zero_trip(op.region_id))
