"""Resolve explicitly conditional access effects at a bound source instance."""


def instance_access_kind(access, operation, query):
    """A dynamic clear flag chooses write versus read-modify-write, not truthy text.

    Static facts retain a conservative read_write effect and the actual control
    expression. Only the finite, bound instance may remove its accumulator read.
    """
    payload = operation.primitive_payload
    if operation.kind != "contraction" or payload is None:
        return access.access_kind
    accumulator = next((a for a in payload.arguments if a.name == "accumulator"), None)
    if accumulator is None or access.id not in accumulator.semantic_fact_ids:
        return access.access_kind
    clear = next((a for a in payload.arguments if a.name == "clear_accum"), None)
    if clear is None or not clear.value_expr_ids:
        return access.access_kind
    if clear.literal is not None or len(clear.value_expr_ids) != 1:
        raise ValueError("ambiguous_accumulator_clear_control")
    value = query.evaluate(clear.value_expr_ids[0], operation.region_id).exact
    if type(value) not in {bool, int} or value not in (0, 1):
        raise ValueError(f"accumulator_clear_unresolved:{operation.id}")
    return "write" if value else "read_write"
