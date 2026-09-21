"""Equivalence of immutable branch guards after compiler block splitting.

This is structural equality, not predicate solving. Memory reads and unknown
calls cannot establish equivalence, even when their printed text is identical.
Loop scope and reaching-write order remain the value resolver's responsibility.
"""


def immutable_guard_key(resolver, expression_id, visiting=frozenset()):
    if expression_id in visiting:
        return None
    expr = resolver.expressions.get(expression_id)
    if expr is None:
        return None
    visiting = visiting | {expression_id}
    if expr.access_leaf_id or expr.expression_class == "unknown":
        return None
    if expr.literal is not None:
        return ("literal", expr.dtype, expr.literal)
    if expr.definition_id:
        definition = resolver.values.definition(expr.definition_id)
        return immutable_guard_key(resolver, definition.value_expr_id, visiting)
    opcode = expr.opcode.removeprefix("tirx.").removeprefix("tir.")
    if opcode.startswith("var:"):
        axis = expr.source.details.get("bound_axis_fact_id")
        return ("axis", expr.dtype, axis) if axis in resolver.axes else None
    if opcode not in {
        "lt",
        "le",
        "gt",
        "ge",
        "eq",
        "ne",
        "and",
        "or",
        "not",
        "add",
        "sub",
        "mul",
        "floordiv",
        "floormod",
        "min",
        "max",
        "cast",
    }:
        return None
    children = tuple(
        immutable_guard_key(resolver, child, visiting) for child in expr.operand_ids
    )
    if not children or any(child is None for child in children):
        return None
    return (opcode, expr.dtype, children)


def matching_guard_contexts(resolver, writer_region, reader_region):
    """Return writer branch contexts implied by identical reader-side guards.

    Evidence includes both controls; same predicate on opposite branches is
    deliberately not a match. No loop context is removed by this function.
    """

    def guards(region):
        ancestors = resolver.ancestors.get(region, set())
        result = []
        for control in resolver.semantic.controls:
            if control.kind != "conditional_branch" or not control.condition_expr_id:
                continue
            side = (
                True
                if control.true_region_id in ancestors
                else False
                if control.false_region_id in ancestors
                else None
            )
            if side is None:
                continue
            key = immutable_guard_key(resolver, control.condition_expr_id)
            if key is not None:
                result.append((control, side, key))
        return result

    removed, evidence = set(), []
    readers = guards(reader_region)
    for writer, side, key in guards(writer_region):
        for reader, reader_side, reader_key in readers:
            if side == reader_side and key == reader_key:
                removed.update(
                    (
                        writer.region_id,
                        writer.true_region_id if side else writer.false_region_id,
                    )
                )
                evidence.extend((writer.id, reader.id))
                break
    return removed, tuple(dict.fromkeys(evidence))
