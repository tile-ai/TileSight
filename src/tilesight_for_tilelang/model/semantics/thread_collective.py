"""Source-level CommReducer interpretation; no target or compiler metadata."""


def reducer_kind(node):
    """Recognize standard single-value reducers, retaining unknown otherwise.

    Check operand identities, not printed names: arbitrary expressions containing
    Add/Max/Min are not the corresponding associative binary reduction.
    """
    from tvm import tirx

    if not isinstance(node, tirx.CommReducer):
        return "unknown"
    if len(node.result) != 1 or len(node.lhs) != 1 or len(node.rhs) != 1:
        return "unknown"
    result = node.result[0]
    kinds = {tirx.Add: "sum", tirx.Max: "max", tirx.Min: "min"}
    kind = kinds.get(type(result))
    if kind is None:
        return "unknown"
    lhs, rhs = node.lhs[0], node.rhs[0]
    if not (
        (result.a.same_as(lhs) and result.b.same_as(rhs))
        or (result.a.same_as(rhs) and result.b.same_as(lhs))
    ):
        return "unknown"
    # Thread-allreduce here requires every lane to participate. Identity values
    # do not contribute to the all-active combine count; predicates other than
    # true remain unsupported at the Work boundary.
    return kind
