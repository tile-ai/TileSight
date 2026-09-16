"""Uniform rectangular intersections using the shared semantic value resolver."""
from math import prod

from tilesight_for_tilelang.contracts.work.valid_region import CopyValidRegion
from tilesight_for_tilelang.model.values.resolver import replay_workload_resolver


def uniform_intersection(lower, upper, extent, size):
    """Exact length only if constant over the entire conservative start interval."""
    if any(type(x) is not int for x in (lower, upper, extent, size)):
        return None
    if lower > upper or extent < 0 or size < 0:
        return None
    if extent == 0 or size == 0:
        return 0
    def length(start):
        return max(0, min(start + extent, size) - max(start, 0))
    # Intersection length is piecewise linear; include every slope change.
    probes = {lower, upper, *(x for x in (-extent, 0, size - extent, size)
                             if lower <= x <= upper)}
    lengths = {length(x) for x in probes}
    return lengths.pop() if len(lengths) == 1 else None


def project_copy_valid_regions(operation, facts, bindings, requested_bytes):
    if operation.kind != "copy":
        return ()
    semantic = getattr(facts, "semantic", None)
    resolver = replay_workload_resolver(semantic, bindings) if semantic is not None else None
    result = []
    for access_id in operation.access_ids:
        access = facts.accesses[access_id]
        buffer = facts.buffers[access.buffer_id]
        if buffer.scope != "global" or access.access_kind not in {"read", "write"}:
            continue
        # Reuse the existing dimension and dtype interpretation, not a second codec.
        from tilesight_for_tilelang.model.lowering.work import _resolve_dimension, _dtype_bytes
        shape = tuple(_resolve_dimension(x, bindings) for x in access.region_shape)
        width = _dtype_bytes(buffer.dtype)
        requested = requested_bytes[access_id]
        shape_known = bool(shape) and all(type(x) is int and x >= 0 for x in shape) and width is not None
        roots = tuple(getattr(access, "index_root_ids", ()))
        sizes = getattr(facts, "buffer_shape_overrides", {}).get(buffer.id, buffer.shape)
        sizes = tuple(_resolve_dimension(x, bindings) for x in sizes)
        valid = None
        reason = "unresolved address or buffer shape; retains requested payload"
        predicate = getattr(access, "predicate_expr_id", None)
        predicate_value = (resolver.evaluate(predicate, operation.region_id).exact
                           if predicate and resolver else None)
        if predicate and predicate_value not in (True, 1):
            if predicate_value is False or predicate_value == 0:
                valid, reason = 0, "explicit copy predicate is false"
            else:
                reason = "copy predicate unresolved; retains requested payload"
        elif (shape_known and resolver is not None and len(roots) == len(shape) == len(sizes)
              and all(type(x) is int and x >= 0 for x in sizes)):
            extents = []
            for root, extent, size in zip(roots, shape, sizes):
                value = resolver.evaluate(root, operation.region_id)
                extents.append(uniform_intersection(value.lower, value.upper, extent, size))
            if all(x is not None for x in extents):
                valid = prod(extents) * width
                reason = "uniform rectangular intersection with declared buffer bounds"
            else:
                reason = "intersection varies or address is unresolved; retains requested payload"
        result.append(CopyValidRegion(
            access.id, operation.id, buffer.id, operation.region_id, roots,
            requested, valid, requested if valid is None else valid,
            "approximate" if valid is None else "exact", reason,
        ))
    return tuple(result)
