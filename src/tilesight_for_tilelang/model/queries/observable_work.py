"""Buffer-level observable use, not instruction DCE or kernel classification.

All writers of an observable buffer are retained, regardless of order or slice.
The source tree and graph are never rewritten by this query.
"""

from collections import defaultdict

from tilesight_for_tilelang.contracts.source.observability import (
    OperationObservability,
    WorkObservability,
)
from tilesight_for_tilelang.model.queries.values import (
    PURE_VALUE_EFFECTS,
    SemanticValueIndex,
)


def analyze_observable_work(semantic) -> WorkObservability:
    """Return one structural selection shared by Work and the report."""
    values = SemanticValueIndex(semantic)
    operations = values.operations
    accesses = {a.id: a for a in semantic.accesses}
    buffers = {b.id: b for b in semantic.buffers}
    calls = {c.id: c for c in semantic.calls}
    call_results = {r: c for c in semantic.calls for r in c.result_expr_ids}
    access_owners = defaultdict(set)
    writers = defaultdict(set)
    views = defaultdict(set)
    for b in semantic.buffers:
        storage = b.source.details.get("storage_identity")
        if storage is not None:
            views[storage].add(b.id)
    for o in semantic.operations:
        for a_id in o.access_ids:
            access_owners[a_id].add(o.id)
            if accesses[a_id].access_kind != "read":
                writers[accesses[a_id].buffer_id].add(o.id)

    blocked = None
    if any(a.key in {"volatile_scope", "volatile"} for a in semantic.annotations):
        blocked = "volatile annotation: private-work elimination disabled"
    elif any(
        c.resolution != "exact" or "opaque" in c.effect_set for c in semantic.calls
    ):
        blocked = "unresolved call effects: private-work elimination disabled"
    elif any(
        o.side_effect_status == "unknown"
        or (o.side_effect_status in {"write", "read_write"} and not o.access_ids)
        for o in semantic.operations
    ):
        blocked = "unresolved memory effects: private-work elimination disabled"
    elif any(a.access_kind == "unknown" for a in semantic.accesses):
        blocked = "unknown access effect: private-work elimination disabled"
    elif any(e.expression_class == "unknown" for e in semantic.expressions):
        blocked = "unknown expression may hide a storage use: private-work elimination disabled"

    def private_buffer(b_id):
        b = buffers[b_id]
        details = b.source.details
        storage = details.get("storage_identity")
        return (
            b.scope in {"local", "fragment", "register"}
            and details.get("storage_identity_schema") == "1"
            and details.get("allocation_origin") == "local_allocation"
            and storage is not None
            and len(views[storage]) == 1
        )

    def candidate(o):
        if o.control_ids or o.kind not in {"arithmetic", "elementwise", "copy", "fill"}:
            return False
        aa = [accesses[a] for a in o.access_ids]
        if any(
            a.access_kind not in {"read", "write"} or a.requested_transport is not None
            for a in aa
        ):
            return False
        if o.primitive_payload and any(
            a.role == "synchronization" for a in o.primitive_payload.arguments
        ):
            return False
        call = calls.get(o.call_occurrence_id)
        if o.kind in {"copy", "fill"}:
            identity = "tl.tileop.copy" if o.kind == "copy" else "tl.tileop.fill"
            if (
                call is None
                or call.operator_identity != identity
                or call.resolution != "exact"
            ):
                return False
            if set(call.effect_set) - {"memory_read", "memory_write"}:
                return False
        elif call is not None and set(call.effect_set) - PURE_VALUE_EFFECTS:
            return False
        writes = [a for a in aa if a.access_kind == "write"]
        if writes:
            if len(writes) != 1 or not private_buffer(writes[0].buffer_id):
                return False
            # Do not elide shared/TMEM/synchronization traffic in this version.
            if any(
                buffers[a.buffer_id].scope
                not in {"global", "local", "fragment", "register"}
                for a in aa
            ):
                return False
        elif aa or o.side_effect_status != "pure":
            return False
        for root in values.operation_roots(o.id):
            for e_id in values.value_dependencies(root):
                embedded = call_results.get(e_id)
                if (
                    embedded
                    and embedded.id != o.call_occurrence_id
                    and (
                        embedded.resolution != "exact"
                        or set(embedded.effect_set) - PURE_VALUE_EFFECTS
                    )
                ):
                    return False
        return True

    # When new reasoning is blocked, retain the established pure-definition rule.
    if blocked:
        excluded = values.unused_definition_operation_ids()
    else:
        candidates = {o.id for o in semantic.operations if candidate(o)}
        live = set()
        pending = list(set(operations) - candidates)

        def use_buffer(b_id):
            pending.extend(writers[b_id] - live)

        def use_roots(roots):
            pending.extend(set(values.owner_operations_for_roots(roots)) - live)
            for root in roots:
                for e_id in values.value_dependencies(root):
                    e = values.expressions[e_id]
                    if e.access_leaf_id:
                        use_buffer(accesses[e.access_leaf_id].buffer_id)

        def use_access(a):
            if a.access_kind != "write":
                use_buffer(a.buffer_id)
            use_roots(
                (
                    *a.index_root_ids,
                    *(r for r in (a.value_root_id, a.predicate_expr_id) if r),
                )
            )

        for c in semantic.controls:
            use_roots(values.control_roots(c))
        for loop in semantic.loops:
            use_roots(
                tuple(
                    r
                    for r in (loop.trip_count_expr_id, loop.work_assignment_expr_id)
                    if r
                )
            )
        for carry in semantic.carries:
            use_buffer(carry.state_buffer_id)
        for a in semantic.annotations:
            use_roots(a.value_expr_ids)
        for layout in semantic.layouts:
            use_roots(layout.mapping_expr_ids)
        # Shape/start/count expressions and explicit token expressions are structural roots.
        for fact in (*semantic.buffers, *semantic.axes, *semantic.accesses):
            for key in (
                "shape_expr_ids",
                "axis_min_expr_id",
                "axis_extent_expr_id",
                "extent_expr_id",
                "region_shape_expr_ids",
            ):
                ids = fact.source.details.get(key, ())
                ids = (ids,) if isinstance(ids, str) else ids or ()
                use_roots(tuple(r for r in ids if r in values.expressions))
        for edge in semantic.explicit_dependencies:
            use_roots(edge.token_expr_ids)
        for a in semantic.accesses:
            if not access_owners[a.id]:
                use_access(a)
        # Calls outside an operation still consume their referenced values/storage.
        owned_calls = {o.call_occurrence_id for o in semantic.operations}
        for c in semantic.calls:
            if c.id not in owned_calls:
                use_roots(c.argument_expr_ids)
                for f in c.argument_fact_ids:
                    if f in accesses:
                        use_access(accesses[f])
                    elif f in buffers:
                        use_buffer(f)
        while pending:
            o_id = pending.pop()
            if o_id in live:
                continue
            live.add(o_id)
            o = operations[o_id]
            use_roots(values.operation_roots(o_id))
            for a_id in o.access_ids:
                use_access(accesses[a_id])
        excluded = candidates - live

    records = []
    for o in semantic.operations:
        ids = tuple(dict.fromkeys(accesses[a].buffer_id for a in o.access_ids))
        disposition = (
            ("unused_local_work" if o.access_ids else "unused_pure_definition")
            if o.id in excluded
            else "retained"
        )
        records.append(
            OperationObservability(
                o.id,
                disposition,
                o.access_ids,
                ids,
                "no observable output, control, address or state consumer; source-work-observability/v1"
                if o.id in excluded
                else blocked
                or "observable use or operation outside removable private-work contract",
            )
        )
    return WorkObservability(tuple(records), blocked)
