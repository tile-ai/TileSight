"""Operation-local pure-expression reuse for achievable workload estimates.

This derived graph never rewrites semantic occurrences, accesses or ownership.
Keys preserve operand order and types: no algebraic/fast-math transformations.
Private fragment reads are stable only during one side-effect-free expression.
"""

from tilesight_for_tilelang.contracts.work.expressions import ComputeExpressionGraph

from tilesight_for_tilelang.contracts import canonical_json
from tilesight_for_tilelang.model.queries.values import PURE_VALUE_EFFECTS

_PURE_NODES = frozenset(
    {
        "add",
        "sub",
        "mul",
        "div",
        "floordiv",
        "floormod",
        "mod",
        "min",
        "max",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and",
        "or",
        "not",
        "select",
        "cast",
        "ramp",
        "broadcast",
    }
)


def build_compute_expression_graph(values, operation_id, roots):
    """Share exact pure expressions, never across operation/definition owners.

    Unsupported identity/effect facts retain occurrence identity. In particular,
    variable display names are not value identities. Read sharing is limited to
    private local.fragment inputs; no cache or global-memory claim is made.
    """
    from tilesight_for_tilelang.model.semantics.catalog.surfaces import resolve_call_surface

    owned = values.owned_compute_nodes(operation_id, roots)
    expressions = values.expressions
    accesses = {item.id: item for item in values.semantic.accesses}
    buffers = {item.id: item for item in values.semantic.buffers}
    calls = {
        root: call for call in values.semantic.calls for root in call.result_expr_ids
    }
    op = values.operations[operation_id]
    # An opaque/effectful nested call can invalidate repeated reads anywhere in
    # the expression. Refuse reuse for the whole operation in that case.
    # BufferLoad indices/predicates live on access facts, not operand_ids.
    # They are evaluated too: an effect there may invalidate private reads
    # elsewhere in the same expression. This traversal is for purity only;
    # it must not add address arithmetic to the owned compute workload.
    closure, pending = set(), list(roots)
    while pending:
        eid = pending.pop()
        if eid in closure:
            continue
        closure.add(eid)
        pending.extend(values.children(eid))
        access_id = expressions[eid].access_leaf_id
        if access_id is not None:
            access = accesses[access_id]
            pending.extend(access.index_root_ids)
            if access.predicate_expr_id is not None:
                pending.append(access.predicate_expr_id)
    unsafe = op.kind in {"atomic", "opaque"} or any(
        expressions[eid].expression_class == "unknown"
        or (
            eid in calls
            and (
                calls[eid].resolution != "exact"
                or bool(set(calls[eid].effect_set) - PURE_VALUE_EFFECTS)
            )
        )
        for eid in closure
    )
    if unsafe:
        return ComputeExpressionGraph(
            operation_id, tuple((eid, eid) for eid in sorted(owned))
        )

    memo, intern, visiting = {}, {}, set()

    def representative(eid):
        if eid in memo:
            return memo[eid]
        if eid in visiting:
            raise ValueError("cyclic semantic expression")
        visiting.add(eid)
        expr = expressions[eid]
        key = ("occurrence", eid)
        owner = values.root_owners.get(eid)
        if expr.definition_id is not None:
            key = ("definition", expr.definition_id, expr.dtype)
        elif owner is not None and owner != operation_id:
            pass
        elif expr.expression_class == "literal":
            key = ("literal", expr.dtype, canonical_json(expr.literal))
        elif expr.expression_class == "reference":
            axis = dict(expr.source.details).get("bound_axis_fact_id")
            if axis is not None:
                key = ("axis", axis, expr.dtype)
        elif expr.expression_class == "load":
            access = accesses[expr.access_leaf_id]
            buffer = buffers[access.buffer_id]
            if buffer.scope == "fragment" and access.access_kind == "read":
                key = (
                    "private_read",
                    expr.dtype,
                    access.buffer_id,
                    tuple(representative(x) for x in access.index_root_ids),
                    None
                    if access.predicate_expr_id is None
                    else representative(access.predicate_expr_id),
                    access.region_shape,
                    access.enclosing_axis_ids,
                )
        elif expr.expression_class in {"compute", "cast"}:
            surface = resolve_call_surface(expr.opcode)
            call = calls.get(eid)
            pure = (
                expr.opcode in _PURE_NODES
                or (
                    surface is not None
                    and bool(surface.effect_set)
                    and not (set(surface.effect_set) - PURE_VALUE_EFFECTS)
                )
                or (
                    call is not None
                    and call.resolution == "exact"
                    and bool(call.effect_set)
                    and not (set(call.effect_set) - PURE_VALUE_EFFECTS)
                )
            )
            if pure:
                key = (
                    "pure",
                    expr.expression_class,
                    expr.opcode,
                    expr.dtype,
                    tuple(representative(x) for x in expr.operand_ids),
                )
        result = intern.setdefault(key, eid)
        memo[eid] = result
        visiting.remove(eid)
        return result

    # Traversal order, not hash-set iteration order, selects representatives.
    for eid in sorted(owned):
        representative(eid)
    return ComputeExpressionGraph(
        operation_id, tuple((eid, memo[eid]) for eid in sorted(owned))
    )
